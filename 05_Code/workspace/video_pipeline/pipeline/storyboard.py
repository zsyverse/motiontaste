"""把 VideoPlan IR 里每个 shot 的 layout 画成线框分镜图，方便在写代码之前先看一眼规划。

    python3 -m pipeline.storyboard <project_dir>      # 输出 <project_dir>/plan_storyboard.png
"""

import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]
_COLORS = ["#5EEAD4", "#A78BFA", "#FBBF24", "#F472B6", "#60A5FA", "#34D399", "#FB923C", "#E5E7EB"]


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_storyboard(plan: dict[str, Any], out_path: Path, panel_w: int = 640) -> Path | None:
    """每个 shot 一格。没有任何 shot 带 layout 时返回 None。"""
    meta = plan["meta_canvas"]
    panel_h = round(panel_w * meta["height"] / meta["width"])
    caption_h, gap, cols = 56, 16, 3
    shots = [(seg, sh) for seg in plan["segments"] for sh in seg["shots"]]
    if not any(it.get("box") for _, sh in shots for it in sh.get("layout") or []):
        return None

    rows = (len(shots) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (panel_w + gap) + gap, rows * (panel_h + caption_h + gap) + gap), "#0B0F14")
    draw = ImageDraw.Draw(sheet)
    label_font, cap_font = _font(15), _font(16)
    color_of: dict[str, str] = {}

    for idx, (seg, sh) in enumerate(shots):
        ox = gap + (idx % cols) * (panel_w + gap)
        oy = gap + (idx // cols) * (panel_h + caption_h + gap)
        draw.rectangle((ox, oy, ox + panel_w, oy + panel_h), fill="#111827", outline="#374151")
        for item in sh.get("layout") or []:
            if not item.get("box"):
                continue
            x, y, w, h = item["box"]
            color = color_of.setdefault(item["element_id"], _COLORS[len(color_of) % len(_COLORS)])
            box = (ox + x * panel_w, oy + y * panel_h, ox + (x + w) * panel_w, oy + (y + h) * panel_h)
            draw.rectangle(box, outline=color, width=2)
            draw.text((box[0] + 5, box[1] + 3), f"{item['element_id']}  {str(item.get('what', ''))[:16]}", font=label_font, fill=color)
        dur = float(sh["local_end_s"]) - float(sh["local_start_s"])
        draw.text((ox, oy + panel_h + 6), f"{seg['segment_id']} / {sh.get('shot_id', '')}  ·  {dur:.1f}s", font=cap_font, fill="#E5E7EB")
        end_state = "；".join(sh.get("end_state") or [])
        draw.text((ox, oy + panel_h + 30), end_state[:44] + ("…" if len(end_state) > 44 else ""), font=label_font, fill="#9CA3AF")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 -m pipeline.storyboard <project_dir>")
    project_dir = Path(sys.argv[1])
    plan = json.loads((project_dir / "video_plan_v1.json").read_text(encoding="utf-8"))
    print(draw_storyboard(plan, project_dir / "plan_storyboard.png") or "plan has no layout to draw")


if __name__ == "__main__":
    main()
