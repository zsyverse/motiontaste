"""Full four-tool replay with scripted replies and the real renderer. No model calls."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness import context, export_steps, four, replay, run
from harness.test_protocol import response
from harness.test_render import PLAN, SOURCE

SEGMENT = "src/Segment_1.tsx"


def run_fixture(d):
    """Run only against a new test directory, even if a caller interrupts the fixture."""
    d.mkdir()
    files = {"video_plan.json": json.dumps(PLAN), "src/Shared.tsx": "export {};", SEGMENT: SOURCE}
    actions = [
        ("write", {"items": [{"path": p, "content": s} for p, s in files.items()]}),
        ("view", {"frame": 52}),
        ("view", {"frame": 45}),
        ("view", {"frame": 45}),
        ("view", {"path": SEGMENT}),
        ("edit", {"items": [{"path": SEGMENT, "old": "#47EAC7", "new": "#EE537F"}]}),
        ("view", {"frame": 45}),
        ("finish", {"summary": "Pink planet with an orbiting satellite."}),
    ]
    replies = [
        response(tool, args, reasoning=f"fixture-step-{i}") for i, (tool, args) in enumerate(actions, 1)
    ]

    def offline_post(*args, **kwargs):
        if (d / "out/final.mp4").exists():
            raise AssertionError("Movie was published before finish")
        return replies.pop(0)

    with four.profile(), patch.object(run.requests, "post", side_effect=offline_post) as transport:
        run.main(
            [
                "--model",
                "qwen-fixture",
                "--prompt",
                "Move a pink planet and its orange satellite to the right.",
                "--width",
                "640",
                "--height",
                "360",
                "--duration",
                "3",
                "--max-images",
                "2",
                "--project-dir",
                str(d),
                "--base-url",
                "http://fixture.invalid",
            ]
        )
    return [call.kwargs["json"] for call in transport.call_args_list]


@unittest.skipUnless(os.environ.get("HARNESS_RENDER_TEST") == "1", "opt-in real Remotion render")
class RealView(unittest.TestCase):
    def test_render_edit_submit_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "project"
            requests = run_fixture(d)
            trace = d / "trace"
            result = json.loads((d / "run_summary.json").read_text())
            self.assertTrue(result["accepted"], result["verification"])
            self.assertEqual(result["view_counts"], {"audit": 1, "render": 2, "cache": 1, "source": 1})
            self.assertEqual(result["sft"]["saved"], 8)
            self.assertTrue((d / "out/final.mp4").is_file())
            self.assertEqual(len(requests), 8)
            self.assertEqual([t["function"] for t in requests[0]["tools"]], four.TOOLS)
            self.assertIn(SOURCE, requests[5]["messages"][-1]["content"])
            self.assertEqual(requests[3]["messages"][-1]["content"][-1]["type"], "image_url")
            turns = json.loads((trace / "turns.json").read_text())
            ops = [turn["ops"][0] for turn in turns]
            self.assertEqual(ops[2]["view"]["sha256"], ops[3]["view"]["sha256"])
            self.assertNotEqual(ops[2]["view"]["sha256"], ops[6]["view"]["sha256"])
            self.assertNotEqual(ops[0]["state_hash"], ops[5]["state_hash"])
            self.assertEqual(ops[4]["state_hash"], ops[0]["state_hash"])
            self.assertEqual(ops[5]["state_hash"], ops[6]["state_hash"])
            self.assertEqual(replay.inspect_calls(d), {"valid": 8})
            exported = export_steps.export(d, 49152, pairs=True, thinking="on")
            self.assertEqual(exported["targets_with_reasoning"], 8)
            stats = replay.check_training(trace / "qwen_on.jsonl")
            self.assertTrue(replay.matches_mode(stats, "on"), stats)
            self.assertEqual(stats["valid_view"], 5)
            rows = [json.loads(line) for line in (trace / "qwen_on.jsonl").read_text().splitlines()]
            self.assertEqual(
                [row["action_verdict"] for row in rows],
                ["accept", "view", "view", "view", "view", "accept", "view", "finish"],
            )
            self.assertNotIn("Viewed source", rows[4]["answer"])
            self.assertIn("Viewed source", rows[5]["prompt"])
            self.assertIn(ops[6]["images"][0]["snap"], rows[7]["images"])
            self.assertNotIn("fixture-step-7", rows[7]["prompt"])
            self.assertIn("fixture-step-8", rows[7]["answer"])
            tokenizer, _ = context.resources()

            def tokens(text):
                return tokenizer.encode(text, add_special_tokens=False).ids

            for row in rows:
                prefix = tokens(row["prompt"])
                full = tokens(row["prompt"] + row["answer"])
                labels = export_steps.target_labels(prefix, full)
                self.assertEqual(labels[: len(prefix)], [-100] * len(prefix))
                self.assertEqual(labels[len(prefix) :], tokens(row["answer"]))
                self.assertNotIn(tokenizer.token_to_id("<|image_pad|>"), labels)
