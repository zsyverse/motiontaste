"""Check and bundle linked evidence. The two 153 MiB adapter packages remain independent."""
import hashlib,json,zipfile,os
from pathlib import Path
from html.parser import HTMLParser
import re
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls=set();self.ids=set();self.sections=0;self.cards=0;self.videos=0;self.images=0
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        label=attrs.get('id')
        if label:
            assert label not in self.ids
            self.ids.add(label)
        if tag=='section':self.sections+=1
        if tag=='div' and attrs.get('class')=='sheet':self.cards+=1
        if tag=='video':self.videos+=1
        if tag=='img':self.images+=1
        self.urls.update(attrs[k] for k in ['href','src'] if attrs.get(k))
def inspect(html):
    links=Links()
    links.feed(html);links.close()
    files=set()
    for url in links.urls:
        if url.startswith('#'):
            assert url[1:] in links.ids
            continue
        path=(ROOT/url).resolve()
        assert path.is_relative_to(ROOT) and path.is_file(),url
        assert not Path(url).is_absolute() and not url.startswith('//')
        files.add(url)
    assert links.cards==4 and links.sections==4
    return links,files
def read(name):return json.loads((HERE/name).read_text())
def verify():
    html=(ROOT/'comparison.html').read_text()
    refs,files=inspect(html)
    manifest=read('adapter_manifest.json'); report=read('video_audit.json')
    for kind in ['archive','short']:
        model=manifest[kind]
        assert model['file'] in files
        assert hashlib.sha256((ROOT/model['file']).read_bytes()).hexdigest()==model['zip_sha256']
    assert refs.videos==len(report['files'])
    ledger=read('action_ledger.json');comparison=read('comparison.json')
    for model,d in report['models'].items():
        summary=comparison[model]
        assert d['tasks']==len(summary['tasks'])==len(ledger[model]['tasks'])==4
        assert summary['accepted']==d['technical_pass'] and summary['rendered']==d['rendered']
        for tid,r in summary['tasks'].items():
            events=ledger[model]['tasks'][tid]
            assert len(events)==r['calls'] and not r['model_error']
            assert sum(e['thought'] for e in events)==r['reasoning_tokens']
            assert sum(e['output'] for e in events)==r['llm_usage']['completion_tokens']
            assert r['format_errors']==sum(bool(x['format_error']) for x in events)
    assert len([p for p in files if p.endswith('/run_summary.json')])==12
    assert len([p for p in files if p.endswith('/trace/calls.jsonl')])==12
    print('Verified',len(files),'files,',refs.videos,'videos,',refs.images,'preview frames')
    return html
def main():
    html=verify()
    # Keep hashes and exact filenames in the small evidence bundle. No model weights inside it.
    html,n=re.subn(r'<a href="(Qwen3\.5-9B-Motion200-CoT-[^"]+\.zip)" download>[^<]+</a>',r'<small style="overflow-wrap:anywhere">适配器独立提供　\1</small>',html)
    assert n==2
    _,files=inspect(html)
    assert all(not name.endswith(('.zip','.pt','.safetensors','.log','.command')) for name in files)
    entries={'comparison.html':html.encode()}
    files.add('eval_tasks.jsonl')
    nsteps=0;nsnaps=0
    for model,group in read('comparison.json').items():
        for tid,row in group['tasks'].items():
            trace=HERE/'paired'/model/tid/'trace'
            decisions=sorted((trace/'decisions').glob('*.json'))
            assert [json.loads(p.read_text())['step'] for p in decisions]==list(range(1,row['steps']+1))
            nsteps+=len(decisions)
            turns=json.loads((trace/'turns.json').read_text())
            snaps={(trace/im['snap']).resolve() for step in turns for op in step['ops'] for im in op.get('images',[])}
            assert all(p.is_relative_to(trace/'snaps') and p.suffix in ('.png','.jpg','.jpeg','.webp') for p in snaps)
            nsnaps+=len(snaps)
            for p in [trace/'context.json',trace/'agent.json',*decisions,*snaps]:
                files.add(p.relative_to(ROOT).as_posix())
    print('Complete trace evidence:',nsteps,'decisions,',nsnaps,'snapshots')
    for m in ('archive_cot_trial','retrain_v3'):
        for filename in ('base_val.json','v3_val.json','supervision.json','training_steps.jsonl'):
            files.add(f'{m}/results/agent/{filename}')
    for fn in ('training_audit.json','cross_archive_val.json','cross_short_val.json','inference_check.json',
        'inference_check_qwen-short.json','inference_check_qwen-archive.json'):
        files.add('retrain_v3/'+fn)
    for filename in sorted(files):
        p=(ROOT/filename).resolve()
        assert p.is_relative_to(ROOT)
        data=p.read_bytes()
        if p.suffix in ('.jsonl','.json','.html','.csv'):
            assert not any(marker in data for marker in (b'Authorization: Bearer ',b'VLLM_API_KEY=',b'HARNESS_API_KEY=',b'BEGIN PRIVATE KEY',b'DEEPSEEK_API_KEY='))
        entries[filename]=data
    entries['README.txt']=('解压整个目录，打开 comparison.html。所有链接均为离线相对路径。两套 PEFT 权重另行提供。\n'
       '报告内含 12 条本地模型的逐次回复记录，包含思考与调用数据。诊断试验单独计分，不并入四题主评测。\n'
       '每题 trace 目录中，calls.jsonl 保留格式重试，turns.json 记录工具动作和反馈，decisions 存放对应步骤的实际上下文与目标，snaps 保存检查帧。\n'
       '未提交的任务即使存在检查预览也不计为视频。SHA256SUMS 可用于核对文件。\n').encode()
    entries['SHA256SUMS']=''.join(hashlib.sha256(d).hexdigest()+'  '+k+'\n' for k,d in entries.items()).encode()
    path=ROOT/'Motion200-evaluation.zip'
    tmp=path.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,data in entries.items():z.writestr(name,data)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert set(entries)==set(z.namelist())
        assert all(z.read(k)==d for k,d in entries.items())
    tmp.replace(path)
    print(path.name,len(entries),path.stat().st_size)
if __name__=='__main__':main()
