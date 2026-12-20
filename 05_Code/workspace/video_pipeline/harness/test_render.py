"""Opt-in real Remotion integration test. No model, paid endpoint or private data needed."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import run, three
from .test_protocol import response


PLAN = {
    "version": "1.0",
    "design_notes": (
        "A bright mint sphere travels across a dark blue field. Its orange satellite moves around it, "
        "making the speed easy to follow. One continuous shot keeps both objects on screen. The sphere "
        "moves from left to right, leaving room at the edges and keeping a consistent radius throughout."
    ),
    "meta_canvas": {"width": 640, "height": 360, "fps": 30, "task_mode": "T2V"},
    "design_tokens": {"palette": {"bg": "#081A30", "text_primary": "#FFFFFF", "accent": "#47EAC7"}},
    "shared_assets": {"media_assets": [], "reusable_components": []},
    "segments": [{"segment_id": "seg_1", "uses_components": [], "uses_media": [], "shots": [{
        "narrative_role": "hook", "duration_s": 3, "visual_blueprint": "Mint circle with a small orange satellite.",
        "layout": [{"element_id": "planet", "what": "mint circle", "placement": "right side near the middle", "inside": None},
                   {"element_id": "satellite", "what": "orange dot", "placement": "near the main circle", "inside": None}],
        "motion_beats": [{"shot_time_s": [0, 1], "action": "Planet starts on the left"},
                         {"shot_time_s": [1, 3], "action": "Planet moves right while its satellite orbits"}],
        "required_texts": [], "end_state": ["Planet at the right", "Satellite remains near the planet"]
    }]}]
}
SOURCE = """import React from 'react';
import { AbsoluteFill, useCurrentFrame } from 'remotion';
export const SegmentScene: React.FC = () => {
  const f = useCurrentFrame();
  return <AbsoluteFill style={{ backgroundColor: '#081A30' }}>
    <svg width={640} height={360} viewBox="0 0 640 360">
      <g transform={'translate('+(90 + 5*f)+' 180)'}>
        <circle r={48} fill="#47EAC7"/>
        <circle r={12} cx={70*Math.cos(f/15)} cy={70*Math.sin(f/15)} fill="#FFB168"/>
      </g>
    </svg>
  </AbsoluteFill>;
};
"""


@unittest.skipUnless(os.environ.get("HARNESS_RENDER_TEST") == "1", "set HARNESS_RENDER_TEST=1 for the real renderer")
class RealRender(unittest.TestCase):
    def test_edit_preview_finish(self):
        broken = SOURCE.replace('<svg width={640} height={360} viewBox="0 0 640 360">', '<div>').replace("</svg>", "</div>")
        replies = [
            response("write", {"items": [{"path": "video_plan.json", "content": json.dumps(PLAN)}]}),
            response("write", {"items": [{"path": "src/Shared.tsx", "content": "export {};"},
                                         {"path": "src/Segment_1.tsx", "content": broken}]}),
            response("edit", {"items": [{"path": "src/Segment_1.tsx", "old": "<div>", "new": '<svg width={640} height={360} viewBox="0 0 640 360">'},
                                        {"path": "src/Segment_1.tsx", "old": "</div>", "new": "</svg>"}]}),
            response("finish", {"summary": "A moving planet and its satellite."})]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "project"
            with three.profile(), patch.object(run.requests, "post", side_effect=replies):
                run.main(["--model", "qwen-fixture", "--no-thinking", "--prompt", "A moving planet with an orbiting satellite",
                          "--width", "640", "--height", "360", "--duration", "3", "--max-steps", "4", "--project-dir", str(d)])
            turns = json.loads((d / "trace/turns.json").read_text())
            self.assertIn("invalid_svg_namespace", turns[1]["ops"][0]["result"])
            self.assertIn("verdict: ACCEPT", turns[2]["ops"][0]["result"])
            result = json.loads((d / "run_summary.json").read_text())
            self.assertTrue(result["accepted"], result["verification"])
            # Preserve the rejected SVG as context for its repair, never as a positive action.
            self.assertEqual(result["steps"], 4)
            self.assertEqual(result["sft"]["saved"], 3)
            self.assertEqual(result["sft"]["omitted"], [{"step": 2, "reason": "reject"}])
            rows = [json.loads(line) for line in (d / "trace/steps.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in rows], [1, 3, 4])
            self.assertIn("invalid_svg_namespace", json.dumps(rows[1]["messages"]))
            self.assertTrue((d / "out/final.mp4").is_file())
            gate = json.loads((d / "out/quality_gate.json").read_text())
            self.assertEqual(gate["video_motion"]["samples"], 90)
            self.assertGreater(gate["video_motion"]["changes"], 0)
