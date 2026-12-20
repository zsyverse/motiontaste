"""Selection-independent checks on the readability evidence."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from posttraining.files import IntegrityError
from posttraining.readability import final_text, plan_change, segment_review


def plan(*seconds):
    shots = [{"required_texts": [{"text": "Same label", "min_read_s": n}]} for n in seconds]
    return json.dumps({"segments": [{"shots": shots}]})


class TextChecks(unittest.TestCase):
    def test_decreased_in_one_shot_only(self):
        delta = plan_change(plan(2, 1), plan(1, 1))
        self.assertEqual(
            delta["decreased"], [{"key": ("seg_1", "shot_1_1", "Same label"), "before": 2, "after": 1}]
        )

    def test_malformed_intermediate_revision_has_no_comparison(self):
        self.assertIsNone(plan_change("", plan(2)))
        self.assertEqual(plan_change("{", plan(2)), {"comparable": False})

    def test_warning_queue_cannot_select_validation(self):
        self.assertTrue(segment_review(dict(stage="segment", policy="review")))
        self.assertFalse(segment_review(dict(stage="segment", policy="validation")))
        self.assertFalse(segment_review(dict(stage="repair", policy="review")))

    def test_gate_tolerance_and_report_integrity_are_distinct(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "out").mkdir()
            (root / "video_plan.normalized.json").write_text(plan(2))
            (root / "out/quality_gate.json").write_text(
                json.dumps({"verdict": "accept", "texts_checked": 1})
            )
            record = dict(
                segment_id="seg_1",
                shot_id="shot_1_1",
                text="Same label",
                minReadS=2,
                readableS=1.8,
                issue=None,
            )
            report = dict(
                textAudit=[record], thresholds=dict(read_time_slack=0.75, audit_min_samples=4)
            )
            source = root / "out/layout_report.json"
            source.write_text(json.dumps(report))
            results = final_text(root, "accept")
            self.assertEqual((results["issues"], len(results["below_nominal"])), (0, 1))
            record["minReadS"] = 1
            source.write_text(json.dumps(report))
            with self.assertRaisesRegex(IntegrityError, "different reading"):
                final_text(root, "accept")
