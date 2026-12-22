"""Use synthetic local video files to test the actual evaluation and reward gate, offline."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from motion1000.rl import reward


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "Requires ffmpeg and ffprobe"
)
class MediaTests(unittest.TestCase):
    def test_motion_validity_and_group_reward(self):
        task = {
            "task_id": "fixture",
            "mode": "T2V",
            "prompt": "A moving color test pattern.",
            "canvas": {"width": 320, "height": 180, "durationInFrames": 120, "fps": 30},
            "meta": {"checks": ["Visible color bars"]},
        }

        def movie(root, source):
            out = root / "out"
            out.mkdir(parents=True)
            (root / "task.json").write_text(
                json.dumps(
                    {
                        "prompt": task["prompt"],
                        "width": 320,
                        "height": 180,
                    }
                )
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    source,
                    "-t",
                    "4",
                    "-c:v",
                    "mpeg4",
                    "-threads",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                    str(out / "final.mp4"),
                ],
                check=True,
            )

        seen = []

        def ask(content, tag, name, need):
            self.assertTrue(any(c["type"] == "image_url" for c in content))
            seen.append(tag)
            if need == "checks":
                return {"checks": [{"n": 1, "holds": True}]}
            return {"winner": "tie"}

        record = {"stop": "accept", "state": "accept"}
        with tempfile.TemporaryDirectory() as tmp:
            a, b, still, missing = [Path(tmp) / name for name in ("a", "b", "still", "empty")]
            movie(a, "testsrc2=size=320x180:rate=30")
            movie(b, "testsrc=size=320x180:rate=30")
            movie(still, "color=black:size=320x180:rate=30")
            results = reward.score_group(
                task, [(d, record) for d in (a, b, still, missing)], ask, opponents=2
            )
            self.assertEqual([r["delivered"] for r in results], [True, True, False, False])
            self.assertEqual([r["reward"] for r in results], [0.925, 0.925, 0.2, 0.0])
            self.assertCountEqual(seen, ["rl_checklist", "rl_checklist", "rl_pair"])
            wrong = {**task, "canvas": {**task["canvas"], "width": 640}}
            self.assertFalse(reward.gate(wrong, a, record)["delivered"])


if __name__ == "__main__":
    unittest.main()
