#!/usr/bin/env python3
"""Canvas sizes for the V2C tasks, from their reference videos (2026-12-12).

    python3 -I work/pipeline/make_v2c_canvas.py

v2c_tasks.jsonl gives every task a 1920x1080 canvas, but most reference videos are not 16:9 (portrait, square, 4:3 ...).
This writes seed_sources/prompt_pool/v2c_canvas.tsv: for each V2C task the canvas with the reference's display aspect
ratio (short side 1080, long side at most 1920, even numbers). build_training_splits.py applies it to the written
tasks; v2c_tasks.jsonl is not edited. fps and durationInFrames are unchanged.
"""
import json, subprocess
from pathlib import Path

DATA = Path(__file__).resolve().parents[2]
PP = DATA / "seed_sources" / "prompt_pool"


def even(x: float) -> int:
    return max(2, 2 * round(x / 2))


def canvas_for(ar: float) -> tuple[int, int]:
    if abs(ar - 16 / 9) < 0.02:
        return 1920, 1080
    if abs(ar - 9 / 16) < 0.01:
        return 1080, 1920
    if ar >= 1:
        return (1920, even(1920 / ar)) if ar > 16 / 9 else (even(1080 * ar), 1080)
    return (even(1920 * ar), 1920) if ar < 9 / 16 else (1080, even(1080 / ar))


def main() -> None:
    rows, missing = [], []
    for l in (PP / "v2c_tasks.jsonl").read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        t = json.loads(l)
        p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,sample_aspect_ratio",
                            "-of", "json", str(DATA / t["reference_video"])], capture_output=True, text=True)
        try:
            s = json.loads(p.stdout)["streams"][0]; w, h = int(s["width"]), int(s["height"])
        except Exception:
            missing.append(t["task_id"]); continue
        sar = s.get("sample_aspect_ratio") or "1:1"
        a, b = (int(x) for x in sar.split(":")) if ":" in sar else (1, 1)
        ar = w / h * (a / b if a and b else 1.0)
        cw, ch = canvas_for(ar)
        rows.append((t["task_id"], cw, ch, w, h, sar, f"{ar:.4f}"))
    (PP / "v2c_canvas.tsv").write_text("task_id\twidth\theight\tref_width\tref_height\tref_sar\tref_aspect\n"
                                       + "".join("\t".join(map(str, r)) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "tasks written;", sum(1 for r in rows if (r[1], r[2]) != (1920, 1080)), "are not 1920x1080;", len(missing), "references unreadable", missing[:5])


if __name__ == "__main__":
    main()
