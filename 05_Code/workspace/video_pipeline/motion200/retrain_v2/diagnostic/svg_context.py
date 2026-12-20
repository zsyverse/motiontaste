"""Causal test: record browser namespace of shape nodes. Add only missing SVG roots to copies.
No model calls, no source edits to a submitted project, no new video scored.
"""
from pathlib import Path
import os,json,hashlib,shutil,subprocess,difflib
home=Path(__file__).resolve().parents[1]
os.chdir(home)
pipeline=home.parent.parent
root=home/'diagnostic'/'svg_root'
cases=['benchmark/agent/base/pp-v18-0249','sampling/v2/pp-v18-0249','benchmark/agent/base/pp-v24-0095','benchmark/agent/v2/pp-v24-0095']
start='<svg width={1080} height={1920} viewBox="0 0 1080 1920" style={{position:"absolute",left:0,top:0}}>'
end='</svg>'
def inject(file,i):
    text=file.read_text()
    if i==2:
        # In this one the shapes are children of two different HTML layers in Shared.
        for marker in ['{/* Swan body - blocky pixel art */}','<text\n        x="0"']:
            s=text.index(marker)
            z=text.index('</AbsoluteFill>',s)
            text=text[:s]+start+'\n      '+text[s:z]+end+'\n    '+text[z:]
    else:
        if i==1:
            s=text.index('{/* stars */}')
            z=text.index('{/* city skyline */}',s)
        else:
            s=text.index('\n',text.index('<AbsoluteFill style='))+1
            z=text.index('</AbsoluteFill>',s)
        text=text[:s]+start+'\n      '+text[s:z]+end+'\n    '+text[z:]
    diff=''.join(difflib.unified_diff(file.read_text().splitlines(keepends=True),text.splitlines(keepends=True),fromfile='original/'+file.name,tofile='svg_root/'+file.name))
    (file.parent.parent/'diff.patch').write_text(diff)
    file.write_text(text)
def probe(d,frames):
    f=d/'src/LayoutProbe.tsx'
    code=f.read_text()
    tag='return { width, height, cell: CELL'
    assert code.count(tag)==1
    f.write_text(code.replace(tag,"""const detached: Record<string,number> = {};
  const attached: Record<string,number> = {};
  const examples: string[] = [];
  root.querySelectorAll('g,path,circle,rect,line,polyline,polygon,ellipse,text,defs,stop').forEach(el => {
    const k = el.tagName.toLowerCase();
    const ok = el.namespaceURI === 'http://www.w3.org/2000/svg';
    const dest = ok ? attached : detached;
    dest[k] = (dest[k]||0)+1;
    if (!ok && examples.length<3) examples.push(el.tagName+' inside '+el.parentElement?.tagName+' ('+el.namespaceURI+')');
  });
  return { detached, attached, examples, width, height, cell: CELL"""))
    out=d/'out'
    cmd=['node',str(pipeline/'renderer/render_final.mjs'),'--project',str(d),'--out',str(out/'unused.mp4'),'--smoke-frames',','.join(map(str,frames)),'--smoke-dir',str(out/'stills'),'--probe-out',str(out/'probe.json'),'--smoke-only','--report',str(out/'audit.json')]
    with (out/'render.log').open('w') as log:
        subprocess.run(cmd,cwd=pipeline,stdout=log,stderr=subprocess.STDOUT,timeout=360,check=True)
    raw=json.loads((out/'probe.json').read_text())
    rows=raw.values() if isinstance(raw,dict) else raw
    rows=sorted(rows,key=lambda r:r['frame'])
    assert [r['frame'] for r in rows]==frames
    return [{'frame':r['frame'],'wrong_ns':sum(r['detached'].values()),'correct_ns':sum(r['attached'].values()),'tags':r['detached'],'example':r['examples'][:1]} for r in rows]
def hashes(p):
    return {str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [*(p/'src').glob('*'),p/'out/final.mp4'] if f.is_file()}
def run(i,name):
    d=home/name
    assert (d/'run_summary.json').exists() and (d/'out/final.mp4').is_file()
    before=hashes(d)
    frames=[24,60,105,138]
    results={}
    folder=root/f'{i+1:02}'
    for method in ('original','with_root'):
        b=folder/method
        b.mkdir(parents=True,exist_ok=True)
        (b/'out').mkdir(exist_ok=True)
        for sub in ('src','public'):shutil.copytree(d/sub,b/sub,dirs_exist_ok=True)
        for f in ['package.json','video_plan.json','contract.json']:shutil.copy2(d/f,b/f)
        if method=='with_root':
            inject(b/'src'/('Shared.tsx' if i==2 else 'Segment_1.tsx'),i)
        rows=probe(b,frames)
        print(i+1,name,method,[(r['frame'],r['wrong_ns'],r['correct_ns']) for r in rows],flush=True)
        results[method]=rows
    assert before==hashes(d)
    assert all(x['wrong_ns']==0 for x in results['with_root'])
    assert all(x['wrong_ns']>0 for x in results['original'])
    assert all(a['wrong_ns']+a['correct_ns']==b['correct_ns'] for a,b in zip(results['original'],results['with_root']))
    (folder/'results.json').write_text(json.dumps(dict(workspace=name,hashes=before,**results),indent=2))
    for method in ('original','with_root'):
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-pattern_type','glob','-i',str(folder/method/'out/stills/*.jpeg'),'-vf','scale=235:-2,tile=4x1:padding=2:color=gray','-frames:v','1','-q:v','2',str(folder/(method+'.jpg'))],check=True)
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-i',str(folder/'original.jpg'),'-i',str(folder/'with_root.jpg'),'-filter_complex','vstack=inputs=2','-frames:v','1','-q:v','2',str(folder/'comparison.jpg')],check=True)
if __name__=='__main__':
    for i,name in enumerate(cases):
        if not (root/f'{i+1:02}'/'comparison.jpg').exists():run(i,name)
