"""Attach before/after samples from the SVG-only diagnostic to the local review page."""
from pathlib import Path
import json
LABELS=[
 '月亮城片头 · 基座','月亮城片头 · 重训 + 抑制重复',
 '天鹅队标志 · 基座','天鹅队标志 · 重训 LoRA']
NOTES=[
 '加上 SVG 容器后，标题和圆形出现了。星点坐标只覆盖 0 到 100 的范围，在 1080 × 1920 画布上全部挤在左上角。月亮由两个重叠的圆组成，无法呈现月牙。',
 '星点重新出现，但“月亮”像黑色椭圆。月牙路径本身已用了画布坐标，外层又做了一次平移。代码还把裁剪路径当作填充色来用。标题在正常文档流中被前面的全屏元素推到了底边。',
 '补上容器后，只能看到左侧一部分字。天鹅的身体使用负坐标，队名的中心又放在局部坐标原点。主画面依然落在可视范围之外。',
 '画面中央出现了一团圆形的冰雾，图案被裁到右下角。比如路径上的点 (590, 620) 缩放后又平移，变成 (1189, 1712)，已超过 1080 像素的宽度。翅膀组件还忽略了接收到的 transform，无法按要求做两次拍翅动作。']
def html():
    root=Path('diagnostic/svg_root')
    if not all((root/f'{i:02}/comparison.jpg').is_file() for i in range(1,5)):return ''
    h="""<section id="diagnostic"><h2>为什么没有主体？</h2>
<p>下面是最早导出的四条视频的代码复现。四条里都有绘图元素被浏览器当成普通 HTML 节点。用相同代码渲染相同的帧，只在副本中补上缺少的 SVG 容器。原始文件经哈希核对没有变化。下排画面仅用于定位问题，不计入成片。</p>
<div class="proofs">"""
    for i in range(4):
        d=root/f'{i+1:02}'
        r=json.loads((d/'results.json').read_text())
        errors=max(x['wrong_ns'] for x in r['original'])
        assert not any(x['wrong_ns'] for x in r['with_root'])
        h+=f"""<div class="proof"><h3>{LABELS[i]}</h3>
<small>同帧对比　·　0.8 秒、2 秒、3.5 秒、4.6 秒</small>
<p>原始代码　·　单帧最多 {errors} 个 SVG 节点放错位置</p>
<a href="{d}/original.jpg"><img src="{d}/original.jpg" loading="lazy" alt="{LABELS[i]} 原始画面四帧"></a>
<p>仅补 SVG 容器　·　0 个节点放错位置</p>
<a href="{d}/with_root.jpg"><img src="{d}/with_root.jpg" loading="lazy" alt="{LABELS[i]} 修改容器后的对照四帧"></a>
<p>{NOTES[i]}</p><div class="row"><a href="{d}/results.json">实际节点统计</a><a href="{d}/with_root/diff.patch">容器改动</a></div></div>"""
    return h+'</div></section>'
