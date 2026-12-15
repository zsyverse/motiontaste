"""把已建好的工作区的 src/style.css 换成当前模板（限定 Tailwind 只扫描本工作区）。用法：python3 patch_style_css.py"""
from pathlib import Path
root = Path(__file__).resolve().parent / "video_pipeline"
tpl = (root / "renderer/template/style.css").read_text()
n = 0
for f in root.glob("batch_*/*/src/style.css"):
    if f.read_text() != tpl:
        f.write_text(tpl)
        n += 1
print("patched", n)
