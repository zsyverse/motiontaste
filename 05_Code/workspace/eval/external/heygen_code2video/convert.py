"""把 HeyGen Code2Video 公开的 50 题转成 video_pipeline/harness 能读的 tasks.jsonl。题目文字原样保留，不改写。

画布以题目为准：写明 1:1 的用 1080x1080，其余都写 16:9，用 1920x1080。
有 4 条参考视频的尺寸和画布不同：2 条 1280x720、1 条 1920x1200、Key_Feature_28 是 1080x1080（题目写的是 16:9）。
时长：取参考视频的时长，换算成 30 fps 的帧数（和题目里写的时长相差不超过 0.35 秒）。
用法：python3 convert.py
"""
import json, subprocess
from pathlib import Path

R = Path(__file__).resolve().parent
rows = []
for t in sorted((R / "raw/tasks").iterdir()):
    g = t / "tests/golden.mp4"
    v = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height,duration", "-of", "json", str(g)],
                                  capture_output=True, text=True, check=True).stdout)["streams"][0]
    prompt = (t / "instruction.md").read_text().strip()
    w = 1080 if "1:1" in prompt[:400] else 1920
    rows.append({"task_id": f"heygen-{t.name}", "split": "external_benchmark", "mode": "T2V",
                 "canvas": {"width": w, "height": 1080, "fps": 30, "durationInFrames": round(float(v["duration"]) * 30)},
                 "assets": [], "prompt": prompt,
                 "meta": {"source": "heygen/code2video-public v5", "category": t.name.rsplit("_", 1)[0],
                          "golden": str(g.relative_to(R)), "golden_size": [v["width"], v["height"]], "golden_duration_s": float(v["duration"])}})
(R / "tasks.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print(len(rows), "tasks,", sum(r["canvas"]["durationInFrames"] for r in rows) / 30, "s in total;",
      sum(r["canvas"]["durationInFrames"] % 30 != 0 for r in rows), "with fractional seconds")
