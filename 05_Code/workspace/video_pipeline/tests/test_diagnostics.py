"""Regression tests for diagnostic-only edit and V2C evidence."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from posttraining.edits import absent_reason, edit_event, visible_inputs
from posttraining.references import compare, frame_span


class EditEvidenceTests(unittest.TestCase):
    def test_within_batch_takes_precedence(self):
        items = [
            {"path": "src/Shared.tsx", "old": "red", "new": "blue"},
            {"path": "src/Shared.tsx", "old": "red", "new": "orange"},
        ]
        current = {"src/Shared.tsx": "red"}
        self.assertEqual(absent_reason(items, 1, current, [current]), "earlier_item_in_batch")

    def test_stale_string_retained(self):
        args = {"items": [{"path": "src/Shared.tsx", "old": "red", "new": "blue"}]}
        op = {"tool": "edit", "args": args, "result": "error: items[0].old matches 0 times"}
        shot = {
            "step": 3,
            "messages": [dict(role="tool", content="earlier text red")],
            "target": {"tool_calls": [dict(name="edit", arguments=args)]},
        }
        result = edit_event(3, op, {"src/Shared.tsx": "green"}, [{"src/Shared.tsx": "red"}], shot)
        self.assertEqual(result["cause"], "older_version")
        self.assertTrue(result["attempted_string_retained"])
        self.assertFalse(result["full_current_source_retained"])

    def test_visible_input_excludes_reasoning_and_image_paths(self):
        messages = [
            dict(
                role="assistant",
                reasoning_content="unused",
                tool_calls=[{"arguments": {"items": [{"new": "x"}]}}],
            ),
            dict(
                role="tool",
                content=[dict(type="text", text="feedback"), dict(type="image", file="unused")],
            ),
        ]
        self.assertEqual(list(visible_inputs(messages)), ["x", "feedback"])


class ReferenceEvidenceTests(unittest.TestCase):
    def test_canvas_uses_display_size_separately_from_encoded_size(self):
        stream = dict(frames=100, width=640, height=480, sar="1:1")
        canvas = dict(width=1440, height=1080)
        table = dict(width="1440", height="1080", ref_width="640", ref_height="480", ref_sar="1:1")
        self.assertEqual(compare(stream, canvas, table), [])
        self.assertEqual(compare(dict(stream, frames=1), canvas, table), ["less_than_two_frames"])
        self.assertEqual(
            compare(dict(stream, sar="4:3"), canvas, table), ["sample_aspect_ratio_changed"]
        )

    def test_last_frame_hold_is_included(self):
        frames = [
            {"best_effort_timestamp_time": "1.0", "duration_time": "0.2"},
            {"best_effort_timestamp_time": "2.0", "duration_time": "5.0"},
        ]
        with patch(
            "posttraining.references.subprocess.check_output",
            return_value=json.dumps({"frames": frames}),
        ):
            self.assertAlmostEqual(frame_span(Path("animated.png")), 6)
