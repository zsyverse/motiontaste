import sys,json,os,shutil
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root.parents[1]);sys.path.insert(0,os.getcwd())
from harness import three,run
group=sys.argv[1]
common='\nKeep reasoning concise and action-oriented. Focus only on essential design decisions, implementation constraints and concrete errors. Avoid repeated analysis, code rehearsal and redundant verification. Preserve full code quality and completeness.'
extra={'A':'','B':common,'C':common+' Use these soft limits for reasoning only, never for tool arguments or code: 2048 tokens for a plan, 1024 for shared helpers, 4096 for segment implementation, 768 for a repair, 128 for finish. For a combined step use the largest applicable limit. Act as soon as ready.'}
three.SYSTEM+=extra[group]
(root/(group+'.txt')).write_text(three.SYSTEM)
old=run.run_one
def job(d,args):
 if shutil.disk_usage(root).free<2*1024**3:raise RuntimeError('disk low')
 try:return old(d,args)
 except Exception as e:
  import traceback
  traceback.print_exc()
  return dict(stop='exception',accepted=False,final_verdict='none',exclusions=[],elapsed_s=0,steps=0,model_calls=0,llm_usage={},tool_counts={})
run.run_one=job
sys.argv=[sys.argv[0],'--reasoning-style','original','--tasks',str(root/'tasks.jsonl'),'--batch-dir',str(root/group),'--parallel','6','--reasoning-effort','low','--base-url','https://api.deepseek.com/v1','--retry-model-errors']
three.main()
