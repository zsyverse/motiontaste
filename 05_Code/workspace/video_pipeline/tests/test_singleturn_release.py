"""No API, network, renderer or GPU calls in these checks."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from motion1000.singleturn import build, bundle, eligible, intake, targets, teacher
from motion1000.singleturn.prompts import HEADER, STOP
from motion1000.singleturn.single_response import content_hash
from tests.test_singleturn import fixture


class DataTests(TestCase):
    def test_source_freeze(self):
        split = eligible.Split({"heldout"})
        raw = fixture()["task"]
        ep = {"task": raw["task_id"], "mp4_sha256": "film"}
        self.assertIsNone(split.reserve(raw, ep))
        copy = {**raw, "task_id": "different", "prompt": "Other words"}
        another = {**ep, "task": "different", "mp4_sha256": "new"}
        self.assertEqual(split.reserve(copy, another), "same_source")
        copy["meta"] = {"source_ids": ["unseen"]}
        self.assertEqual(split.reserve({**copy, "prompt": " a  Shape!! "}, another), "same_prompt")
        self.assertEqual(split.reserve(copy, {**another, "mp4_sha256": "film"}), "same_movie")
        self.assertIsNone(split.reserve(copy, another))

    def test_complete_target_and_file_identity(self):
        raw = fixture()
        t = raw["task"]
        item = intake.Subject(22, t, "fixture", {"source_ids": t["meta"]["source_ids"]}, {}, [])
        plan = next(build.selection(raw))[2]
        self.assertIsNone(plan)
        _, _, plan = list(build.selection(raw))[1]
        row = build.example(t, 22, "scene", raw["messages"][4], plan=plan)
        files = targets.validate(item, row)
        self.assertEqual(targets.existing_plan(row), plan)
        self.assertEqual(len(files), 2)
        case = {"task": t, "plan": plan}
        with self.assertRaisesRegex(ValueError, "Different plan"):
            targets.validate(item, row, case, {**files, "video_plan.json": content_hash("different")})
        with self.assertRaisesRegex(ValueError, "Different student question"):
            targets.validate(item, {**row, "text": "tool history" + row["text"]})
        wrong = deepcopy(row)
        wrong["turns"][0]["cot"] = 0
        with self.assertRaisesRegex(ValueError, "Broken single-turn"):
            targets.validate(item, wrong)
        with self.assertRaisesRegex(ValueError, "forbidden regeneration"):
            targets.validate(intake.Subject(502, t, "heldout", item.episode, {}, []), row, case)

    def test_accepted_fix_needs_real_feedback_and_prefix_only(self):
        desc = [("write", "partial"), ("write", "failed"), ("edit", "accept"), ("finish", "finish")]
        turns = []
        decisions = []
        history = "brief"
        for n, (kind, verdict) in enumerate(desc, 1):
            ignored = "failed" if n == 2 else None
            shared = {"step": n, "kind": kind, "verdict": verdict, "has_reasoning": True}
            turns.append(
                {**shared, "targets": 10, "cot": 2, "ignore": ignored, "files": ["src/Segment_1.tsx"]}
            )
            decisions.append(
                {
                    **shared,
                    "previous": desc[n - 2][1] if n != 1 else None,
                    "saved": not ignored,
                    "context_only": ignored,
                    "feedback_visible": n == 3,
                }
            )
            history += HEADER + "answer" + str(n) + STOP
            if n in (2, 3):
                history += "<|image_pad|>"
        ep = {
            "task": "example",
            "source_ids": ["s"],
            "turns": turns,
            "text": history,
            "images": ["a", "b"],
        }
        fixes = list(intake.repair_steps(ep, {"decisions": decisions}))
        self.assertEqual([x["step"] for x in fixes], [3])
        row = bundle.repair_row(ep, fixes)
        self.assertEqual([t["step"] for t in row["turns"] if not t["ignore"]], [3])
        self.assertEqual(row["images"], ["a"])
        self.assertNotIn("answer4", row["text"])
        self.assertIn("answer2", row["text"])
        self.assertIsNone(ep["turns"][0]["ignore"])
        decisions[2]["feedback_visible"] = False
        self.assertFalse(list(intake.repair_steps(ep, {"decisions": decisions})))
        decisions[2]["previous"] = "accept"
        with self.assertRaisesRegex(ValueError, "feedback order"):
            list(intake.repair_steps(ep, {"decisions": decisions}))


class SpendingTests(TestCase):
    def test_no_unfunded_or_replayed_request(self):
        spec = {
            "uid": "u",
            "mode": "plan",
            "task": fixture()["task"],
            "style": "planner",
            "limit": 2500,
        }
        body = teacher.payload(spec)
        hold = teacher.request_cost(body)
        from json import dumps

        self.assertGreater(hold, 8 * spec["limit"])
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "queues").mkdir()
            (base / "queues/one.jsonl").write_text(dumps(spec) + "\n")
            with (
                patch.object(teacher, "balance", return_value=hold + 10000),
                patch.object(teacher, "send") as send,
            ):
                teacher.run(base, "one", 1, None, hold - 1)
                send.assert_not_called()
                send.return_value = (
                    {"cost": hold, "uncertain": True, "kind": "timeout", "status": 0},
                    None,
                )
                teacher.run(base, "one", 1, None, hold)
                teacher.run(base, "one", 1, None, hold * 2)
                send.assert_called_once()
                db = teacher.connect(base)
                self.assertEqual(teacher.report(db)["paid_or_reserved_cny"], hold / 1e6)
                db.close()
                (base / "queues/one.jsonl").write_text(dumps({**spec, "limit": 2600}) + "\n")
                with self.assertRaisesRegex(ValueError, "Changed task"):
                    teacher.run(base, "one", 1, None, hold * 2)

    def test_no_thinking_disabled(self):
        from copy import copy

        body = teacher.payload({"mode": "plan", "task": fixture()["task"], "style": "outline"})
        other = copy(body)
        other["thinking"] = {"type": "disabled"}
        with self.assertRaisesRegex(ValueError, "Unexpected request"):
            teacher.request_cost(other)
