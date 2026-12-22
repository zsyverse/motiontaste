"""Copy source files without collecting generated tasks, media, weights or logs."""
import re
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
dest = Path(__file__).resolve().parents[1] / 'workspace'
pipeline = root / 'video_pipeline'
# Training entry points and public documentation are maintained in this repository.
# Never replace them with an older workspace or import new private deployment notes.
paths = {root / name for name in ('ARCHITECTURE.md','DATA_INVENTORY.md')}
paths.update(p for p in root.glob('docs/*.md')
             if p.name != 'POST_TRAINING.md' and (dest / 'docs' / p.name).is_file())
paths.update(root.glob('*.legacy.md'))
paths.update(root.glob('eval/*.py'))
paths.update(root.glob('eval/*.md'))
paths.update((root / 'eval/external/heygen_code2video').glob('*.py'))
paths.update((root / 'eval/external/heygen_code2video').glob('*.md'))
paths.update(pipeline / name for name in ('package.json','requirements.txt','tsconfig.json','__main__.py','.gitignore','motion1000/view1k/node','motion1000/view1k/omit.txt'))
paths.update(pipeline.glob('*.md'))
for folder in ('harness','pipeline','tests','renderer','posttraining','motion1000','motion200'):
    for f in (pipeline / folder).rglob('*'):
        if set(f.relative_to(pipeline).parts) & {'repair_diagnostic','videos','data','pilot','pack','archive_cot_trial','__pycache__','node_modules','out','paired','raw','snapshots','checkpoints','results'}:
            continue
        if f.suffix in {'.py','.sh','.sbatch','.mjs','.ts','.tsx','.css','.md','.html','.js'}:
            if f.suffix in {'.html','.js','.css'} and f.parent.name not in {'web','template','guide'}:
                continue
            paths.add(f)
protected = {
    'harness/context.py', 'posttraining/cli.py', 'README.md',
    'motion1000/README.md', 'motion1000/view1k/README.md', 'motion200/posttraining/README.md',
    'tests/test_training.py', 'tests/test_training_model.py', 'tests/test_rl.py',
    'tests/test_rl_verl.py', 'tests/test_rl_media.py',
}
paths.difference_update(pipeline / name for name in protected)
paths.discard(root / 'eval/README.md')
paths = {p for p in paths if not any(
    p.is_relative_to(pipeline / 'motion1000' / package) for package in ('training', 'rl')
)}
for src in sorted(paths):
    if src.is_symlink() or not src.is_file() or not src.resolve().is_relative_to(root):
        raise ValueError(src)
    dst = dest / src.relative_to(root)
    dst.parent.mkdir(exist_ok=True, parents=True)
    text = src.read_text()
    text = re.sub(r'^#SBATCH --account=\S+\n', '', text, flags=re.M)
    text = re.sub(r'/Users/[^/]+/data/', '~/data/', text)
    text = re.sub(r'/home/[^/]+/zsy/', '$HOME/motiontaste/', text)
    text = re.sub(r'-u [a-z]+ (?=-o [\'"]%i)', '-u $USER ', text)
    text = re.sub(r'-l [a-z]+[0-9]{4} ', '', text)
    text = re.sub(r'10(?:\.\d{1,3}){3}\b', 'motion-gpu', text).replace('ssh -F /dev/null -p 2222 ', 'ssh ')

    text = re.sub(r'(?<=squeue -h -u )\w+ ', '$USER ', text)
    text = re.sub(r'gpu-a100-01 \w+_a100', 'gpu-node motion-reservation', text)
    text = re.sub(r'(#SBATCH --partition=gpu_small,gpu),\w+', r'\1', text)
    if src.name == 'bridge.py':
        text = re.sub(r'("--account", default=)"\w+"', r'\1os.getenv("SLURM_ACCOUNT")', text)
        text = text.replace('        "-A",\n        args.account,', '        *(["-A", args.account] if args.account else []),')
    dst.write_text(text.rstrip() + '\n' if text else '')
    dst.chmod(0o755 if src.stat().st_mode & 0o111 else 0o644)
print(f'Copied {len(paths)} files')
