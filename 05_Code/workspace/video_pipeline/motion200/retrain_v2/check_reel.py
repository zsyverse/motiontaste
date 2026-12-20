"""Test local player controls, links and exported bytes against the offline film review."""
from pathlib import Path
import tempfile, json,subprocess,os,sys,hashlib,base64,html,re
from html.parser import HTMLParser
root=Path(__file__).resolve().parent
os.chdir(root)
films=json.load(open('film_results.json'))
if '--final' in sys.argv:
    assert films['complete'] and films['diagnostic']['complete']
    assert len(films['runs'])==32 and len(films['diagnostic']['runs'])==2
rows=films['runs']+films['diagnostic']['runs']
completed={r['media']['sha256'] for r in rows if r['mp4']}
assert all(r['outcome']!='pending' for r in rows)
hashes=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for p in Path('diagnostic/svg_root').glob('*/results.json'):
    j=json.load(open(p))
    for name,digest in j['hashes'].items():assert hashes(Path(j['workspace'])/name)==digest
for name,digest in json.load(open('diagnostic/bead_color/results.json'))['source_hashes'].items():
    assert hashes(Path('prompt_test/pp-v50-0039')/name)==digest
class Links(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=set();self.hrefs=[];self.clips=[]
    def handle_starttag(self,t,attrs):
        a=dict(attrs)
        if 'id' in a:assert a['id'] not in self.ids;self.ids.add(a['id'])
        for k in ('href','src','poster'):
            if k in a and not a[k].startswith('data:'):self.hrefs.append(a[k])
        if t=='video':
            u=a['src']
            if u.startswith('data:'):s=hashlib.sha256(base64.b64decode(u.split(',',1)[1],validate=True)).hexdigest()
            else:s=hashes(Path(u))
            self.clips.append(s)
results={}
for name in ('agent_videos.html','agent_report.html','agent_reel.html'):
    page=Path(name).read_text()
    l=Links();l.feed(page);l.close()
    for link in l.hrefs:
        path,_,anchor=link.partition('#')
        if path:
            assert Path(path).is_file() and Path(path).stat().st_size>0,(name,link)
            if anchor:assert 'id="'+anchor+'"' in Path(path).read_text(),link
        else:assert anchor in l.ids,(name,anchor)
    assert set(l.clips)==completed and len(l.clips)==len(completed)
    results[name]={'links':len(l.hrefs),'videos':len(l.clips),'sha256':hashes(Path(name))}
print('checked',results)
chrome='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
test=r"""<script>
window.addEventListener('load',()=>{
 setTimeout(()=>{
  try{
    const v=[...document.querySelectorAll('video')],d=x=>document.getElementById(x),assert=(ok,name)=>{if(!ok)throw Error(name)}
    assert(v.every(el=>!el.error&&el.duration===Number(el.dataset.end)),'failed video decode')
    assert(v.every(el=>el.parentElement.querySelector('a').href===el.src),'download link')
    d('pos').value=60
    d('pos').dispatchEvent(new Event('input'))
    assert(v.every(el=>el.paused&&Math.abs(el.currentTime-2)<.0005),'pause or seek')
    d('next').click()
    assert(v.every(el=>Math.abs(el.currentTime-61/30)<.0005),'next')
    d('prev').click()
    assert(v.every(el=>Math.abs(el.currentTime-2)<.0005),'previous')
    d('moving').click()
    const visible=[...document.querySelectorAll('article:not([hidden])')].length
    assert(visible===document.querySelectorAll('article[data-moves="1"]').length,'visible motion button')
    d('moving').click()
    assert(!document.querySelector('article[hidden]'),'restore all')
    d('pos').value=d('pos').max;d('pos').dispatchEvent(new Event('input'))
    assert(v.every(el=>Math.abs(el.currentTime-el.duration+1/30)<.0005),'end frame clamp')
    d('start').click()
    assert(v.every(el=>!el.paused&&el.currentTime<.05),'replay')
    d('toggle').click()
    assert(v.every(el=>el.paused),'pause')
    document.body.setAttribute('data-qc','PASS '+v.length+' clips, '+visible+' move')
  }catch(e){document.body.setAttribute('data-qc','FAIL '+e.message)}
 },600)
})
</script>"""
with tempfile.TemporaryDirectory(prefix='motion200-reel-qc-') as tmp:
    tmp=Path(tmp)
    dest=tmp/'test.html'
    dest.write_text(Path('agent_reel.html').read_text().replace('</body>',test+'</body>'))
    args=[chrome,'--headless=new','--no-first-run','--no-default-browser-check','--disable-background-networking','--disable-extensions','--disable-component-update','--disable-sync','--disable-gpu','--user-data-dir='+str(tmp/'profile'),'--window-size=1340,850','--virtual-time-budget=3000','--dump-dom',dest.as_uri()]
    p=subprocess.run(args,capture_output=True,text=True,timeout=50)
    status=re.search(r'<body data-qc="([^"]+)"',p.stdout)
    assert p.returncode==0 and status and status[1].startswith('PASS'),(status[1] if status else 'no report',p.stderr[-480:])
    print(status[1])
    results['controls']=status[1]
    assert status[1]==f"PASS {len(completed)} clips, {sum(r['motion'] for r in rows)} move"
Path('diagnostic/film_qc.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
