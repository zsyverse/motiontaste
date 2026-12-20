"""Does the submitted bead animation work once the single colour call is fixed?
Reproduce at 10 instants on a private copy, and measure in 1920x1080 composition pixels.
No changes to training or to Agent output. No video export.
"""
from pathlib import Path
import json, shutil,math,difflib,subprocess
from svg_context import hashes,home,pipeline

def run():
    orig=home/'prompt_test/pp-v50-0039'
    before=hashes(orig)
    summary=json.loads((orig/'run_summary.json').read_text())
    assert not summary['rendered'] and 'Non-numeric strings' in summary['verification']
    test=home/'diagnostic/bead_color'
    out=test/'out'
    out.mkdir(exist_ok=True, parents=True)
    for name in ('src','public'):
        shutil.copytree(orig/name,test/name,dirs_exist_ok=True)
    for name in ('contract.json','video_plan.json','package.json'):
        shutil.copy2(orig/name,test/name)
    seg=test/'src/Segment_1.tsx'
    initial=seg.read_text()
    wrong="interpolate(hue, [46, 60], ['#FFE48A', '#FFC46B'], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' })"
    fix="interpolateColors(hue, [46, 60], ['#FFE48A', '#FFC46B'])"
    assert initial.count(wrong)==1
    code=initial.replace(wrong,fix).replace('  interpolate,\n','  interpolate, interpolateColors,\n',1)
    seg.write_text(code)
    (test/'diff.patch').write_text(''.join(difflib.unified_diff(initial.splitlines(keepends=True),code.splitlines(keepends=True),fromfile='original/Segment_1.tsx',tofile='color_only/Segment_1.tsx')))
    probe=test/'src/LayoutProbe.tsx'
    tag='return { width, height, cell: CELL'
    assert probe.read_text().count(tag)==1
    # Read-only observation. SVG local units are the composition's 1920x1080 units.
    probe.write_text(probe.read_text().replace(tag,"""const beadShapes = Array.from(root.querySelectorAll('svg > g > circle:first-child')).map((el) => {
    const m = (el.parentElement as unknown as SVGGElement).transform.baseVal.getItem(0).matrix;
    return [m.e, m.f, Number(el.getAttribute('r'))];
  });
  const thread = root.querySelector('svg > path') as SVGPathElement;
  const pathData = thread.getAttribute('d');
  let threadLength: number|null;
  try {threadLength = thread.getTotalLength()} catch {threadLength = null}
  return { beadShapes, threadLength, pathData, width, height, cell: CELL"""))
    frames=[0,6,12,18,24,30,45,60,90,119]
    cmd=['node',str(pipeline/'renderer/render_final.mjs'),'--project',str(test),'--out',str(out/'unused.mp4'),'--smoke-frames',','.join(map(str,frames)),'--smoke-dir',str(out/'stills'),'--probe-out',str(out/'probe.json'),'--smoke-only','--report',str(out/'audit.json')]
    with (out/'render.log').open('w') as log:
        subprocess.run(cmd,cwd=pipeline,stdout=log,stderr=subprocess.STDOUT,timeout=240,check=True)
    raw=json.loads((out/'probe.json').read_text())
    rows=sorted(raw.values(),key=lambda r:r['frame'])
    assert [r['frame'] for r in rows]==frames
    assert all(len(r['beadShapes'])==12 and r['pathData'].startswith('M L') for r in rows)
    distances=[math.dist(x[:2],y[:2]) for r in rows for x,y in zip(r['beadShapes'],r['beadShapes'][1:])]
    diameters={q[2]*2 for r in rows for q in r['beadShapes']}
    assert len(diameters)==1
    spans=[max(y)-min(y) for y in ([r['beadShapes'][i][1] for r in rows] for i in range(12))]
    assert before==hashes(orig)
    metrics=dict(frames=frames,size=summary['canvas'],count=12,adjacent_center_distance=[round(min(distances),2),round(max(distances),2)],diameter=diameters.pop(),max_y_excursion=round(max(spans),3),thread_length=[r['threadLength'] for r in rows],model_submission=False,source_hashes=before)
    print(metrics)
    (test/'results.json').write_text(json.dumps(metrics,indent=2)+'\n')
    # Pull four frames from distinct phases, left to right across the first and second rows.
    chosen=[6,30,60,119]
    inp=[a for f in chosen for a in ('-i',str(out/f'stills/frame_{f:05d}.jpeg'))]
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y',*inp,'-filter_complex','[0][1]hstack=2[t];[2][3]hstack=2[b];[t][b]vstack=2,scale=1200:-2','-frames:v','1','-q:v','2',str(test/'sample.jpg')],check=True)
if __name__=='__main__':run()
