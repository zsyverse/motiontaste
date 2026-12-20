import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from . import quality, run, three


def frame(x=None, color="white"):
    im = Image.new("RGB", quality.SAMPLE, "#060915")
    if x is not None:
        ImageDraw.Draw(im).ellipse((x, 30, x+20, 50), fill=color)
    return im


def verdict(images):
    gate = {"verdict": "accept"}
    quality.check_motion(gate, quality.motion((30*i, f) for i, f in enumerate(images)), "test")
    return gate


class TestQuality(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name) / "test"
        run.setup(self.d, "test", 640, 360, 4)
        self.out = self.d / "out"
        self.audit = self.out / "audit"
        self.audit.mkdir()
        self.probe = {str(i): dict(frame=i, width=640, height=360, invalidSvgTags={}, texts=[], grid=["101"])
                      for i in (0, 30, 60)}
        (self.out / "audit_render.json").write_text(json.dumps({"ok": True, "smokeFrames": len(self.probe)}))
        for i in (0, 30, 60):
            frame(i).save(self.audit / f"frame_{i:05d}.jpeg")

    def preview(self):
        (self.out / "layout_probe.json").write_text(json.dumps(self.probe))
        return quality.preview(self.d, {"verdict": "accept", "frames": 3}, 640, 360)

    def test_motion_blank_still_sparse_and_holds(self):
        self.assertIn("blank_video", verdict([frame(), frame()])["hard"][0])
        self.assertIn("static_video", verdict([frame(20), frame(20)])["hard"][0])
        self.assertEqual(verdict([frame(1), frame(10), frame(20)])["verdict"], "accept")
        self.assertEqual(verdict([frame(5, "red"), frame(5, "blue")])["verdict"], "accept")
        self.assertEqual(verdict([frame(1), frame(2)] + [frame(2)] * 6)["verdict"], "review")
        self.assertIn("missing_frames", verdict([frame(1)])["hard"][0])

    def test_svg_namespace_is_a_hard_failure(self):
        self.assertEqual(self.preview()["verdict"], "accept")
        self.probe["30"]["invalidSvgTags"] = {"circle": 3, "g": 2}
        gate = self.preview()
        self.assertEqual(gate["verdict"], "reject")
        self.assertIn("invalid_svg_namespace", gate["hard"][0])
        self.assertIn("viewBox", gate["hard"][0])

    def test_persistent_offscreen_shapes_require_review(self):
        self.probe["0"]["svgBounds"] = {"total": 54, "outside": 52, "cropped": 1}
        self.assertEqual(self.preview()["verdict"], "accept")
        self.probe["30"]["svgBounds"] = self.probe["0"]["svgBounds"]
        gate = self.preview()
        self.assertEqual(gate["verdict"], "review")
        self.assertIn("offscreen_shapes", str(gate["soft"]))
        self.assertIn("cropped_shapes", str(gate["soft"]))

    def test_single_argument_axis_mismatch_is_review_only(self):
        src = self.d / "src/Segment_1.tsx"
        src.write_text('<g transform={`translate(${offsetY}) rotate(30)`} />')
        gate = self.preview()
        self.assertEqual(gate["verdict"], "review")
        self.assertIn("translation_axis", gate["soft"][0])
        for value in ("translate(0, ${offsetY})", "translate(${offsetX})", "translateY(${offsetY}px)",
                      "translate(${opacity})"):
            src.write_text('<g transform={`' + value + '`} />')
            self.assertEqual(self.preview()["verdict"], "accept")

    def test_quoted_title_case(self):
        (self.d / "task.json").write_text(json.dumps({"prompt": 'Title card "Sky Walk"'}))
        plan = {"segments": [{"shots": [{"required_texts": [{"text": "SKY WALK"}]}]}]}
        (self.d / "video_plan.json").write_text(json.dumps(plan))
        self.assertIn("quoted_copy", self.preview()["soft"][0])
        (self.d / "task.json").write_text(json.dumps({"prompt": 'Title card "SKY WALK"'}))
        self.assertEqual(self.preview()["verdict"], "accept")

    def test_text_bounds_and_extreme_zoom_are_measured(self):
        gate = {"verdict": "reject", "hard": ["[required_text_faint] too faint"]}
        self.probe["30"]["texts"] = [dict(text="Star", opacity=1, visibleRatio=0.5, x=550, y=50, w=180, h=100)]
        self.probe["30"]["maxTransformRatio"] = 120
        self.probe["60"]["maxTransformRatio"] = 145
        quality.check_bounds(gate, self.probe, 640, 360)
        self.assertIn("x=550..730", gate["hard"][0])
        self.assertIn("145 times", gate["soft"][0])
        self.assertEqual(gate["verdict"], "reject")

    def test_incomplete_probes_rejected(self):
        for key, bad in (("width", 320), ("frame", 90), ("error", "probe error"), ("grid", None), ("invalidSvgTags", None)):
            with self.subTest(key=key):
                original = self.probe["30"]
                self.probe["30"] = dict(original, **{key: bad})
                self.assertIn("invalid_probe", self.preview()["hard"][0])
                self.probe["30"] = original
        (self.audit / "frame_00030.jpeg").write_bytes(b"partial file")
        self.assertEqual(self.preview()["verdict"], "reject")
        (self.audit / "frame_00030.jpeg").unlink()
        self.assertEqual(self.preview()["verdict"], "reject")

    def test_corrupt_video_rejected(self):
        path = self.out / "corrupt.mp4"
        path.write_bytes(b"corrupt")
        gate = quality.movie(path, {"verdict": "accept"}, 320, 180, 30)
        self.assertEqual(gate["verdict"], "reject")
        self.assertIn("invalid_mp4", gate["hard"][0])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_real_decode_frame_count_and_shape(self):
        path = self.out / "test.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=1",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
        gate = quality.movie(path, {"verdict": "accept"}, 320, 180, 30)
        self.assertEqual(gate["verdict"], "accept", gate)
        self.assertEqual(gate["video_motion"]["samples"], 30)
        for width, n in ((321, 30), (320, 31)):
            self.assertEqual(quality.movie(path, {"verdict": "accept"}, width, 180, n)["verdict"], "reject")

    def test_review_separated_from_publication(self):
        (self.d / "video_plan.json").write_text("{}")
        def fake_render(ws, clean):
            (clean / "out").mkdir()
            (clean / "out/final.mp4").write_bytes(b"review")
            return {"verdict": "review", "soft": ["please check"]}
        ws = three.Studio(self.d, 2)
        with patch.object(three.Studio, "_verify_clean", fake_render):
            result = ws.verify()
        self.assertTrue(result["rendered"])
        self.assertFalse(result["accepted"])
        self.assertEqual(result["artifact"], "out/review.mp4")
        self.assertFalse((self.out / "final.mp4").exists())
        self.assertTrue((self.out / "review.mp4").is_file())
        ws.unsubmitted()
        self.assertFalse((self.out / "review.mp4").exists())
