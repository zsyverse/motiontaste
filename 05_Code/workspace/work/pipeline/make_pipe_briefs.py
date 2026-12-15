# Per-part pipeline briefs for Codex: review (rv2), first revise (rev2), re-review (rr2), second revise (rev3), re-review (rr3).
# usage: make_pipe_briefs.py <iteration> <short> <style|coverage>
import glob, os, re, sys
SP='/Users/zhoushengyao/data/work/pipeline'
PP='/Users/zhoushengyao/data/seed_sources/prompt_pool'
it, sh, mode = sys.argv[1:4]
R1=f'{PP}/iterations/v133_revise_new'; R2=f'{PP}/iterations/v134_revise_new2'
os.makedirs(R1, exist_ok=True); os.makedirs(R2, exist_ok=True)
rv_t=open(f'{SP}/subq/rv2_v117_q01.txt').read(); rev_t=open(f'{SP}/subq/rev2_v117_q01.txt').read()
I0=f'{PP}/iterations/v117_bench_styles'
if mode=='coverage':
    a=rv_t.index('This is a style batch'); b=rv_t.index('- Long tasks (meta.long true)')
    rv_t=rv_t[:a]+'This is a coverage batch: slots carry coverage categories (slot hints.coverage; the ones the writer used are in meta.coverage). Judge in particular:\n- Coverage: each claimed category is really present in the request, serves the source, is not forced, and is tested by a check in observable terms. A category the writer left out is fine when the notes say why.\n'+rv_t[b:]
    a=rev_t.index('- Style: the look named in meta.coverage'); b=rev_t.index('- Long tasks (meta.long true)')
    rev_t=rev_t[:a]+'- Coverage: a category the reviewer calls forced or absent is removed from the prompt wording and from meta.coverage rather than forced in another way.\n'+rev_t[b:]
if mode=='styletype':
    b=rv_t.index('- Long tasks (meta.long true)')
    rv_t=rv_t[:b]+'- Type: each slot also fixes the kind of video (slot video_type; taxonomy.md section 2.2) and the writer chose one of the offered document topics for it. Is the video really of that kind (unless the type is 3 or 4, not an explainer or timeline of the topic); would a real requester plausibly ask for it; is every organisation, product, event, team or person invented.\n- Presentation form and motion requirement: when the slot has hints.presentation_form or hints.motion_requirement and the writer used it, it is really present in the request, in the requester\'s words, fits the topic, and (for the motion requirement) is tested by a check. Leaving a hint out is fine when the notes say why.\n- Detail level: a one_line or short_brief request does not write out shots or time codes; a full_spec request has time codes that add up to the duration.\n- meta.shot_plan (tasks with more than one view): one shot-role label of taxonomy.md section 4.2 per view, in the order of the prompt, and meta.shots is their number.\n'+rv_t[b:]
    b=rev_t.index('- Long tasks (meta.long true)')
    rev_t=rev_t[:b]+'- Type: the video stays of the slot\'s kind (slot video_type); if the reviewer says it turned into an explainer or timeline, rebuild the request around what that kind of requester wants, with invented names only. A presentation form or motion requirement the reviewer calls forced is removed rather than forced another way. Keep meta.shot_plan in step with the views and meta.shots equal to their number.\n'+rev_t[b:]
if mode=='video':
    a=rv_t.index('This is a style batch'); b=rv_t.index('- Long tasks (meta.long true)')
    rv_t=rv_t[:a]+'This is a real-video batch (stream S2): each slot\'s source is a real video record (caption, sections) and the request describes a video like it for an invented requester. Judge in particular:\n- Fidelity: the request keeps the kind of video, the purpose and order of the source\'s sections, its layout and motion; it is not a different video on the same topic.\n- Names: nothing from source.brand_names and no real organisation, product, event, team or person appears; unchecked real figures were replaced by invented ones for the invented entity.\n- Detail level: a one_line or short_brief request does not write out shots or time codes; a full_spec request has time codes that add up to the duration.\n- meta.shot_plan: one shot-role label of taxonomy.md section 4.2 per view, in the order of the prompt, and meta.shots is their number.\n'+rv_t[b:]
    a=rev_t.index('- Style: the look named in meta.coverage'); b=rev_t.index('- Long tasks (meta.long true)')
    rev_t=rev_t[:a]+'- Source: the request stays a description of a video like the slot\'s source video (same kind, same order of sections), with invented names only. Keep meta.shot_plan in step with the views (labels of taxonomy.md section 4.2) and meta.shots equal to their number.\n'+rev_t[b:]
if mode=='type':
    a=rv_t.index('This is a style batch'); b=rv_t.index('- Long tasks (meta.long true)')
    rv_t=rv_t[:a]+'This is a type-balance batch of long videos: each slot fixes the kind of video (slot video_type: 1 brand and marketing film, 2 product or interface demo, 5 kinetic typography, 8 event or festival piece, 9 sports or game graphics) and the writer chose one of the offered document topics for it. Judge in particular:\n- Type: is the video really of the slot\'s kind (taxonomy.md section 2.2) and not an explainer or a timeline of the topic; would a real requester of that kind plausibly ask for it; is every organisation, product, event, team or person in it invented.\n- Detail level: a one_line or short_brief request does not write out shots or time codes; a full_spec request has time codes that add up to the duration.\n- meta.shot_plan: one shot-role label of taxonomy.md section 4.2 per view, in the order of the prompt, and meta.shots is their number.\n'+rv_t[b:]
    a=rev_t.index('- Style: the look named in meta.coverage'); b=rev_t.index('- Long tasks (meta.long true)')
    rev_t=rev_t[:a]+'- Type: the video stays of the slot\'s kind (slot video_type); if the reviewer says it turned into an explainer or timeline, rebuild the request around what that kind of requester wants, with invented names only. Keep meta.shot_plan in step with the views (labels of taxonomy.md section 4.2) and meta.shots equal to their number.\n'+rev_t[b:]
d=f'{PP}/iterations/{it}'; n=0
for w in sorted(glob.glob(d+'/write_in_q*.jsonl')):
    part=re.search(r'write_in_(q\d+)\.jsonl',w).group(1); num=part[1:]; key=f'{sh[1:]}{part}'
    T=f'{d}/tasks_{part}.jsonl'; V=f'{d}/review_g{num}.json'
    X1=f'{R1}/tasks_{key}.jsonl'; V1=f'{R1}/review_h{key}.json'; X2=f'{R2}/tasks_{key}.jsonl'; V2=f'{R2}/review_h{key}.json'
    def W(name, text): open(f'{SP}/agyq/{name}_{sh}_{part}.txt','w').write(text)
    rv=rv_t.replace(f'{I0}/tasks_q01.jsonl',T).replace(f'{I0}/write_in_q01.jsonl',w).replace(f'{I0}/review_g01.json',V)
    W('rv2',rv)
    def rev(review, tasks, out, chk, extra=''):
        s=rev_t.replace(f'{I0}/review_g01.json',review).replace(f'{I0}/tasks_q01.jsonl',tasks).replace(f'{I0}/write_in_q01.jsonl',w)
        s=s.replace(f'{PP}/iterations/v122_revise_styles/tasks_117q01.jsonl',out).replace(f'{SP}/subq/chk_rev_v117_q01',f'{SP}/agyq/{chk}_{sh}_{part}')
        return s+extra
    W('rev2',rev(V,T,X1,'chk_rev2'))
    def rr(revised, review_prev, orig_note, out):
        s=rv.replace(T,revised).replace(V,out)
        return s+f"""
These tasks are REVISIONS. Each replaces the task named in its meta.replaces; the earlier review that asked for the revision is {review_prev} (look up the replaced id there for its "reason" and "fix"){orig_note}. Besides the rubric, judge whether that problem is really solved and whether the revision introduced a new one. Same verdict rule: revise only for an objective problem that remains."""
    W('rr2',rr(X1,V,'',V1))
    EXTRA="""
These tasks were already revised once and the re-review still found a problem (the review file above is that re-review; the ids in it are the revised ids ending in r, and your new ids end in rr). Fix exactly that problem, and make sure every check matches explicit wording of the prompt, that the checks together fail a render that drops any required action or section, that every on-screen text the request requires is in quotes, and that every stated fact agrees with the source. If a task cannot be made sound, leave it out."""
    W('rev3',rev(V1,X1,X2,'chk_rev3',EXTRA))
    W('rr3',rr(X2,V1,f' (the first review is {V})',V2))
    n+=1
    print(f'{it} {sh} {part}')
