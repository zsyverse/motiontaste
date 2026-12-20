"""Fail closed on stale evidence. Test the policy independently of Motion200 counts."""

import tempfile
import unittest
from pathlib import Path

from motion1000.choose import dump, take_unique
from posttraining.catalog import canonical, input_key, source_components
from posttraining.curriculum import recovery, standalone
from posttraining.files import IntegrityError, local, unique, workspace
from posttraining.media import checks
from posttraining.packing import check_target
from posttraining.policy import GROUPS, assign
from posttraining.selection import verify_groups
from posttraining.validation import mean_nll, paired_delta


class SplitTests(unittest.TestCase):
    def test_input_normalization_keeps_visual_conditions(self):
        self.assertEqual(canonical("　ＴＥＳＴ\n"), canonical("test"))
        self.assertNotEqual(
            input_key(dict(prompt="same", reference_video="a")),
            input_key(dict(prompt="same", reference_video="b")),
        )

    def test_connected_sources(self):
        tasks = {
            "t1": dict(meta=dict(source_ids=["s1", "s2"])),
            "t2": dict(meta=dict(source_ids=["s2"])),
            "v1": dict(meta=dict(linked_pool_task_id="t2"), reference_video="v"),
            "v2": dict(meta={}, reference_video="v"),
            "unrelated": dict(meta={}),
        }
        self.assertCountEqual(
            [frozenset(x) for x in source_components(tasks)],
            [frozenset({"t1", "t2", "v1", "v2"}), frozenset({"unrelated"})],
        )

    def test_quota_counts_acceptances_only(self):
        tasks = [
            dict(prompt=p, meta=dict(source_ids=[s])) for p, s in [("p", "a"), ("q", "a"), ("q", "c")]
        ]
        self.assertEqual(
            [t["prompt"] for t in take_unique(tasks, 2, lambda _: 0, set(), set())], ["p", "q"]
        )

    def test_cannot_replace_a_different_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "frozen.jsonl"
            file.write_text("frozen")
            with self.assertRaises(FileExistsError):
                dump(file, [])
            self.assertEqual(file.read_text(), "frozen")

    def test_evidence_path_must_be_local(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "alias").symlink_to(root.parent)
            for name in ("/tmp", "../escape", "alias/out.txt"):
                with self.assertRaises(IntegrityError):
                    local(root, name)
            with self.assertRaises(IntegrityError):
                workspace(root, "sub/task")


class PolicyTests(unittest.TestCase):
    def test_higher_priority_rules_win(self):
        self.assertEqual(assign("val", "", True, "reject", 10001), "validation")
        self.assertEqual(assign("train", "skip", True, "failed", 0), "previous_skip")
        self.assertEqual(assign("train", "", True, "reject", 10001), "source")
        self.assertEqual(assign("train", "", False, "accept", 1, shared_asset=True), "asset")
        self.assertEqual(assign("train", "", False, "failed", 10001), "context")
        self.assertEqual(assign("train", "", False, "review", 10001), "review")
        self.assertEqual(assign("train", "", False, "partial", 10001), "long")
        self.assertEqual(assign("train", "", False, "partial", 10000), "core")

    def test_invalid_target(self):
        with self.assertRaises(IntegrityError):
            assign("train", "", False, "accept", 0)
        with self.assertRaises(IntegrityError):
            assign("train", "", False, "unknown", 7)
        row = dict(
            task="t",
            step=3,
            thinking=True,
            prompt="<think>\n",
            reasoning_tokens=1,
            answer="x\n</think>\n\n<tool_call>x</tool_call><|im_end|>\n",
        )
        check_target(row)
        for suffix in ("", "</think>\n", row["answer"] + row["answer"]):
            with self.assertRaises(IntegrityError):
                check_target(dict(row, answer=suffix))

    def test_single_turn_excludes_retry_and_later_steps(self):
        x = dict(policy="core", stage="plan_only", step=1, call=1, history=0, previous=None)
        self.assertTrue(standalone(x))
        for diff in (dict(history=2), dict(call=2), dict(step=2), dict(policy="long")):
            self.assertFalse(standalone(x | diff))

    def test_recovery_requires_diagnostic_and_preview(self):
        x = dict(policy="core", previous="failed", feedback_visible=True, verdict="accept")
        self.assertTrue(recovery(x))
        self.assertFalse(recovery(dict(x, feedback_visible=False)))
        self.assertFalse(recovery(dict(x, verdict="partial")))
        self.assertFalse(recovery(dict(x, previous="review")))

    def test_mask_omissions_and_duplicates(self):
        groups = {k: [] for k in GROUPS}
        entries = [dict(line=1, policy="core"), dict(line=2, policy="context")]
        for core, context in [([1, 2], []), ([1, 2], [1]), ([1], []), ([True], [2]), ([0], [2])]:
            mask = dict(line_base=1, groups=dict(groups, core=core, context=context))
            with self.assertRaises(IntegrityError):
                verify_groups(mask, entries, 2)
        mask = dict(line_base=1, groups=dict(groups, core=[1], context=[2]))
        self.assertEqual(len(verify_groups(mask, entries, 2)), 2)

    def test_duplicate_score_join(self):
        with self.assertRaises(IntegrityError):
            unique([("task", 2), ("task", 2)], lambda x: x, "NLL")


class MetricTests(unittest.TestCase):
    def test_weights_follow_label_count(self):
        rows = [
            dict(weights={"nll": 1}, losses={"base": {"nll": 1}}),
            dict(weights={"nll": 3}, losses={"base": {"nll": 3}}),
        ]
        self.assertAlmostEqual(mean_nll(rows, "base", "nll"), 2.5)
        self.assertEqual(paired_delta([-1, -1], draws=100)["high"], -1)
        self.assertEqual(paired_delta([-1, 2], draws=100), paired_delta([-1, 2], draws=100))

    def test_media_requires_exact_frames_and_gate(self):
        canvas = dict(width=320, height=180, fps=30, durationInFrames=30)
        gate = {"video_motion": {"samples": 30}}
        stream = dict(width=320, height=180, avg_frame_rate="30/1", nb_frames="30", duration="1.0")
        self.assertTrue(all(checks(canvas, gate, stream, 30).values()))
        self.assertFalse(checks(canvas, gate, stream, 29)["frames"])
        self.assertFalse(checks(canvas, {}, stream, 30)["gate"])
        self.assertFalse(checks(canvas, gate, dict(stream, width=12), 30)["size"])
