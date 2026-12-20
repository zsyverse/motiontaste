"""Isolated prompt test for short clips. Prompt text only; the same 3 tools and ordinary renderer."""
from pathlib import Path
import os,sys,requests
home=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(home.parent.parent))
from harness import run, three, context, task

system="""Design and deliver a short, polished motion graphic in Remotion. You have exactly three tools: write, edit, finish. One tool call in each response. Use small, complete files and finish promptly. You cannot open files or call other tools. Previews, TypeScript diagnostics and renders come back automatically."""

def short_brief(prompt,w,h,dur,media=None):
    assert not media
    return f"""## Client request
{prompt}

## Canvas
{w}x{h}, 30 fps, exactly {dur} seconds.

## Delivery
Call write with items (an array of objects with path and content).
1. Write video_plan.json with ONE segment. Use the plan format below, compact fields, only the shots required. Each visible word requested by the client must be spelled correctly.
2. Write both source files together in one write. One segment means nothing is shared. src/Shared.tsx needs only the line 'export {{}};'. Put all art, layout and motion in src/Segment_1.tsx. Aim for 60-110 concise lines. Use array maps instead of repeated definitions. Import React from 'react' and only the necessary functions from 'remotion'. Export const SegmentScene: React.FC = () => {{ ... }}. All code must be self-contained.
3. On a failed check, fix the file with write, or use edit with items [{{path,old,new}}] for a known unique literal match. A missing file must be written. If a correction fails twice, simplify and rewrite the affected file. Once the visible brief is met and previews pass, call finish alone.

## Screen and animation
Use useCurrentFrame() and useVideoConfig() for deterministic motion. Every SVG shape, group, filter or gradient must be nested inside ONE full-frame <svg width={{{w}}} height={{{h}}} viewBox="0 0 {w} {h}">. Plain HTML cannot display SVG shapes without their parent svg. Position the svg absolutely at top 0 left 0. Use absolutely positioned HTML overlays for legible titles, layered above the art. No normal-flow stacking. Leave 6% margins. Keep the main action large, obvious and timed as requested. Pay attention to contrast, visual hierarchy, subtle depth and meaningful detail. No external files, network, timers, CSS animation or unseeded randomness.
""" + task.plan_format()

standard_memory=context.add_memory
def short_memory(user,state,kept):
    text=standard_memory(user,state,kept)
    assert isinstance(text,str)
    text=text.replace('Read current files as needed. Keep reasoning concise. Use targeted edits. Recheck stale failures before submitting.',
                      'Only write, edit, finish exist. Work from the supplied source. Complete missing files with write. Keep changes short.')
    last=state.get('last_actions') or []
    if not state.get('file_last_modified_step'):
        action='Use write to deliver a compact plan with one segment.'
    elif state.get('remaining_files'):
        action='Use write for missing files. Shared.tsx can contain only export {};. Put the complete animation inside Segment_1.tsx with all SVG shapes inside a single full-frame svg.'
    elif last and 'verdict: ACCEPT' in last[-1][-1]:
        action='If the requested subject, words and actions are visible in the previews, call finish now. Do not edit working code.'
    else:
        action='If needed, write the entire faulty file again, simpler. Otherwise finish.'
    return text+'\nNext action: '+action

class Sampler:
    exceptions=requests.exceptions
    RequestException=requests.RequestException
    @staticmethod
    def post(url,*a,**kw):
        assert url=='http://127.0.0.1:39490/v1/chat/completions' and kw['json']['model']=='qwen-agent-v2'
        kw['json']['repetition_penalty']=1.10
        return requests.post(url,*a,**kw)

if __name__=='__main__':
    three.SYSTEM,three.brief=system,short_brief
    context.add_memory=short_memory
    run.requests=Sampler
    print('Prompt-only diagnostic with repetition_penalty=1.10, unchanged three-tool sandbox',flush=True)
    three.main()
