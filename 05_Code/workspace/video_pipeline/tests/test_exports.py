"""Exercise the public exporter against isolated, synthetic execution records."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness.export_steps import export


class ExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.trace = self.work / "trace"
        (self.trace / "decisions").mkdir(parents=True)
        self.out = self.trace / "steps.jsonl"
        self.out.write_text("previous")
        tools = [{"name": name} for name in ("write", "edit", "finish")]
        (self.trace / "agent.json").write_text(json.dumps({"tools": tools}))
        self.summary = dict(
            accepted=True,
            exclusions=[],
            final_verdict="accept",
            stop="finished",
            steps=2,
            model="test",
            settings={"context_budget": 2048, "thinking": True},
        )
        self.turns = [
            {"ops": [{"tool": "write", "args": {"items": []}, "result": "Saved file.\nFAILED: TS"}]},
            {"ops": [{"tool": "finish", "args": {"summary": "ok"}}]},
        ]
        for i, turn in enumerate(self.turns, 1):
            op = turn["ops"][0]
            call = {"name": op["tool"], "arguments": op["args"]}
            history = [] if i == 1 else [{"role": "tool", "content": "Saved file.\nFAILED: TS"}]
            row = {"step": i, "target": {"tool_calls": [call]}, "messages": history}
            (self.trace / f"decisions/{i:04}.json").write_text(json.dumps(row))
        length = patch("harness.export_steps.length", return_value=50)
        self.addCleanup(length.stop)
        length.start()

    def do_export(self):
        (self.trace / "turns.json").write_text(json.dumps(self.turns))
        return export(self.work, 2048, self.summary)

    def test_drop_bad_target_preserve_observation(self):
        stats = self.do_export()
        self.assertEqual(stats["omitted"], [{"step": 1, "reason": "failed"}])
        row = json.loads(self.out.read_text())
        self.assertEqual(row["step"], 2)
        self.assertIn("FAILED", row["messages"][0]["content"])

    def test_missing_feedback_cannot_implicitly_pass(self):
        self.turns.pop()
        with self.assertRaisesRegex(ValueError, "Missing execution records"):
            self.do_export()
        self.assertEqual(self.out.read_text(), "previous")

    def test_bad_last_record_cannot_overwrite_previous_export(self):
        self.turns[0]["ops"][0]["result"] = "Saved file.\nverdict: ACCEPT"
        self.turns[1]["ops"][0]["args"]["summary"] = "different"
        with self.assertRaisesRegex(ValueError, "step 2"):
            self.do_export()
        self.assertEqual(self.out.read_text(), "previous")

    def test_unsuccessful_finish_cannot_be_a_target(self):
        self.turns[1]["ops"][0]["result"] = "error: failed"
        with self.assertRaisesRegex(ValueError, "No successful submission"):
            self.do_export()

    def test_wrong_snapshot_order(self):
        file = self.trace / "decisions/0001.json"
        file.write_text(json.dumps(dict(json.loads(file.read_text()), step=2)))
        with self.assertRaisesRegex(ValueError, "step 1"):
            self.do_export()
