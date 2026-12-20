"""Regression checks for single-response supervision and an unchanged earlier split."""

import copy
import json
from pathlib import Path
from unittest import TestCase

from motion1000.singleturn import build, prompts

ROOT = Path(__file__).resolve().parents[2]
PLAN = {
    "name": "write",
    "arguments": {"items": [{"path": prompts.PLAN, "content": '{"theme":"original"}'}]},
}
SCENE = {
    "name": "write",
    "arguments": {
        "items": [
            {"path": prompts.CODE[0], "content": "export {};"},
            {"path": prompts.CODE[1], "content": "export const SegmentScene = () => null;"},
        ]
    },
}


def fixture():
    def assistant(call):
        return {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Test fixture.",
            "tool_calls": [call],
        }

    return {
        "task": {
            "task_id": "example",
            "prompt": "A shape.",
            "canvas": {"width": 1080, "height": 1080, "fps": 30, "durationInFrames": 240},
            "meta": {"source_ids": ["source"]},
        },
        "steps": [
            {"step": 1, "kind": "write", "files": [prompts.PLAN], "verdict": "partial", "ignore": None},
            {
                "step": 2,
                "kind": "write",
                "files": list(prompts.CODE),
                "verdict": "accept",
                "ignore": None,
            },
        ],
        "messages": [
            {"role": "system", "content": "OLD-SYSTEM"},
            {"role": "user", "content": "OLD-USER"},
            assistant(PLAN),
            {
                "role": "tool",
                "content": "Saved video_plan.json.\nOK: Files created\nMissing files: src/Shared.tsx, src/Segment_1.tsx.",
            },
            assistant(SCENE),
            {"role": "tool", "content": "FUTURE-TOOL"},
        ],
    }


class SingleTurn(TestCase):
    def test_ingestion_never_reroutes_a_failed_or_corrected_turn(self):
        x = fixture()
        self.assertEqual([e[0] for e in build.selection(x)], ["plan", "scene"])
        for key, bad_values in (
            ("ignore", ("reject", "missing_reasoning", "long")),
            ("kind", ("edit", "write+write")),
            ("verdict", ("review", "partial", "failed")),
            ("files", ([prompts.CODE[-1]],)),
            ("files", ([prompts.PLAN, *prompts.CODE],)),
        ):
            for bad in bad_values:
                with self.subTest(key=key, bad=bad):
                    r = copy.deepcopy(x)
                    r["steps"][1][key] = bad
                    self.assertEqual(list(build.selection(r)), [("plan", 0, None)])
        x["steps"][0]["ignore"] = "long"
        self.assertEqual([e[0] for e in build.selection(x)], ["scene"])
        x["steps"][0]["verdict"] = "failed"
        self.assertEqual(list(build.selection(x)), [])

    def test_scene_context_must_be_available_before_answer(self):
        row = fixture()
        row["messages"][3]["content"] = "Files missing"
        with self.assertRaisesRegex(ValueError, "compiled plan"):
            list(build.selection(row))

    def test_each_question_has_one_isolated_target(self):
        x = fixture()
        for phase, i, plan in build.selection(x):
            reply = x["messages"][2 + 2 * i]
            r = build.example(x["task"], 9, phase, reply, plan=plan)
            prefix, answer = r["text"].split(prompts.HEADER)
            self.assertEqual(prefix.count(prompts.STOP), 2)
            self.assertEqual(answer.count(prompts.STOP), 1)
            self.assertIn(reply["reasoning_content"], answer)
            for forbidden in (
                "OLD-SYSTEM",
                "OLD-USER",
                "FUTURE-TOOL",
                "<tool_response>",
                "Test fixture.",
                "SegmentScene = ()",
            ):
                self.assertNotIn(forbidden, prefix)
            self.assertEqual('"theme":"original"' in prefix, phase == "scene")
            with self.assertRaisesRegex(ValueError, "Assistant text"):
                build.example(x["task"], 9, phase, reply, plan=plan, original="wrong")
        self.assertNotIn('"theme":"original"', prompts.prompt(x["task"], "direct"))
        with self.assertRaisesRegex(ValueError, "Incorrect"):
            prompts.prompt(x["task"], "direct", "{}")
        with self.assertRaisesRegex(ValueError, "Incorrect"):
            prompts.prompt(x["task"], "scene")

    def test_assignment_is_by_brief_before_splitting_into_examples(self):
        root = ROOT / "reports/singleturn_20261220/pack"
        if not (root / "manifest.json").is_file():
            self.skipTest("The local experiment is optional")
        m = json.loads((root / "manifest.json").read_text())
        sets = []
        for key in ("train", "validation"):
            file = root / (key + ".jsonl")
            self.assertEqual(build.sha(file), m[key]["sha256"])
            rows = list(build.rows(file))
            self.assertEqual(len(rows), m[key]["rows"])
            ids = {r["ordinal"] for r in rows}
            self.assertTrue(all((i <= 500 if key == "train" else 500 < i <= 550) for i in ids))
            sets.append(ids)
            for r in rows:
                self.assertEqual(len(r["turns"]), 1)
                self.assertGreater(r["turns"][0]["cot"], 0)
                self.assertFalse(r["turns"][0]["ignore"])
                self.assertEqual(r["text"].count(prompts.HEADER), 1)
        self.assertTrue(sets[0].isdisjoint(sets[1]))
