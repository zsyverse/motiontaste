"""Replay recorded text transactions in memory, without compiling or changing any artifact."""
from video_audit import HERE,MODELS,read,tasks
from harness.feedback import digest
from collections import Counter
import re,json

def miss(item,files,committed,older,seen):
    path,needle=item['path'],item['old']
    # Audit only. Never apply these approximate replacements.
    src=files.get(path,'')
    strip=lambda text:re.sub(r'\s+','',text)
    compact=strip(needle)
    if needle in committed.get(path,''):kind='earlier_item_in_batch'
    elif any(needle in s for k,s in files.items() if k!=path):kind='other_file'
    elif any(needle in state.get(path,'') for state in older):kind='older_version'
    elif compact and compact in strip(src):kind='only_after_removing_space'
    else:kind='other'
    sig=(digest(files),path,needle)
    rec=dict(cause=kind,repeated_same_target_in_same_state=sig in seen,needle_chars=len(needle))
    seen.add(sig)
    return rec

def replay(root):
    committed={};events=[];older=[];seen=set();saved=0
    for index,turn in enumerate(read(root/'trace/turns.json'),1):
        for op in turn['ops']:
            if op['tool'] not in ('edit','write'):continue
            result=op['result']
            staged=committed.copy()
            rec={'step':index,'items':len(op['args']['items'])}
            for n,item in enumerate(op['args']['items']):
                path=item['path']
                if op['tool']=='write':
                    staged[path]=item['content']
                    continue
                src=staged.get(path,'')
                needle=item['old']
                pos=src.find(needle)
                if pos<0 or src.find(needle,pos+1)>=0:
                    assert f'items[{n}].old matches ' in result and result.startswith('error:'),(root,index)
                    assert ('matches 0 times' in result)==(pos<0)
                    rec.update(outcome='missing' if pos<0 else 'ambiguous',path=path,first_bad_item=n,discarded_items=n)
                    if pos<0:rec.update(miss(item,staged,committed,older,seen))
                    break
                staged[path]=src.replace(needle,item['new'],1)
            if result.startswith('Saved '):
                assert 'outcome' not in rec and digest(staged)==op['state_hash'],(root,index)
                older.append(committed);committed=staged;saved+=1
                rec.update(outcome='saved')
                if op['tool']=='edit':
                    rec['check_failed']='FAILED:' in result[:200]
                    rec['preview_rejected']='verdict: REJECT' in result[:200]
            elif 'outcome' not in rec:
                assert result.startswith('error:'),(root,index)
                rec.update(outcome='unchanged' if 'Files already contain this version' in result else 'other')
            if op['tool']=='edit':events.append(rec)
    if (root/'run_summary.json').exists():
        for k,v in committed.items():
            assert (root/k).read_text()==v,(root,k)
    return saved,events

def audit(partial=False):
    report={}
    for model in MODELS:
        per_task={};saved=0
        for tid in tasks():
            d=HERE/'paired'/model/tid
            if not partial:assert (d/'run_summary.json').is_file()
            count,evs=replay(d);saved+=count
            per_task[tid]=evs
        rows=[ev for events in per_task.values() for ev in events]
        totals=dict(edits=len(rows),outcomes=dict(Counter(e['outcome'] for e in rows)),
            missing_details=dict(Counter(e['cause'] for e in rows if 'cause' in e)),
            repeated_misses=sum(e.get('repeated_same_target_in_same_state',False) for e in rows),
            matched_before_rollback=sum(e.get('discarded_items',0) for e in rows),
            saved_check_failed=sum(e.get('check_failed',False) for e in rows),
            saved_preview_rejected=sum(e.get('preview_rejected',False) for e in rows),
            verified_writes_and_edits=saved,by_batch_size={})
        for label,lo,hi in [('one',1,1),('two_or_three',2,3),('four_plus',4,float('inf'))]:
            sample=[e for e in rows if lo<=e['items']<=hi]
            totals['by_batch_size'][label]=dict(edits=len(sample),saved=sum(e['outcome']=='saved' for e in sample))
        print(model,totals)
        report[model]=dict(totals=totals,details=per_task)
    if not partial:
        (HERE/'edit_audit.json').write_text(json.dumps(dict(method='Replay each batch in order and verify recorded hashes. Report first mismatch per edit. Ordered diagnostic tests: earlier match before batch; exact in other current file; exact in older version; ignoring all whitespace; none. No fuzzy edits were attempted.',models=report),indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':audit()
