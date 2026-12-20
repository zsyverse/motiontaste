from pathlib import Path
import json,os,zipfile,hashlib
os.chdir(Path(__file__).parent)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def emit(name,pairs):
    temp=Path(name+'.part')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for src,dst in pairs:
            z.write(src,dst,compress_type=zipfile.ZIP_STORED if src.suffix in ('.jpg','.safetensors') else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as z:
        assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
    temp.replace(name)
    print(name,sha(Path(name)))
def dataset():
    items=[]
    for f in ['DATA_V2.md','eval_tasks.jsonl','repack.py','model.py','train.py','train_v2.py','preflight.py','lowmem.py','env.sh','run.sh','paired.py','serve_v2.sh','make_eval.py','inspect_run.py','confirm_adapters.py','summarize.py','evaluate_v2.sh','verify_weights.py','build_report.py','template.html']:
        items.append((Path(f),f))
    if 'longrows' in Path('lowmem.py').read_text():items.append((Path('longrows.py'),'longrows.py'))
    items.extend((p,str(p)) for p in sorted(Path('data').glob('*.json*')))
    for img,h in json.loads(Path('data/images.json').read_text()).items():
        p=Path('pack/images')/img
        assert sha(Path('..')/p)==h
        items.append((Path('..')/p,str(p)))
    emit('Motion200-v2-data.zip',items)
if __name__=='__main__':dataset()
