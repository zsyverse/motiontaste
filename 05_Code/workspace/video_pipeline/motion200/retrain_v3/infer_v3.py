"""Run the thinking Agent V3 adapter through the project's three-tool harness."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from harness import run,three

def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--tasks',required=True)
    p.add_argument('--batch-dir',required=True)
    p.add_argument('--base-url',default='http://127.0.0.1:31490/v1')
    a=p.parse_args(argv)
    with three.profile():
        run.main(['--model','qwen-agent-v3','--max-steps','15',
                  '--max-tokens','49152','--context-budget','98304','--thinking','--reasoning-style','short',
                  '--base-url',a.base_url,'--tasks',a.tasks,'--batch-dir',a.batch_dir])
if __name__=='__main__':main()
