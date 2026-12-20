"""Render this local report at two viewport sizes in isolated Chrome profiles."""
from pathlib import Path
import subprocess, tempfile, os, html
os.chdir(Path(__file__).resolve().parent)
chrome='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
with tempfile.TemporaryDirectory(prefix='motion200-qc-') as temp:
    for size,dest in [('1260,850','wide'),('390,844','phone')]:
        profile=Path(temp)/dest
        report=Path('agent_report.html').resolve().as_uri()
        if dest=='phone':
            wrapper=Path(temp)/'frame.html'
            wrapper.write_text(f'<html><body style="margin:0;background:#999"><iframe style="border:none" width="390" height="844" src="{html.escape(report)}"></iframe></body></html>')
            report=wrapper.resolve().as_uri()
        check=['--headless=new','--no-first-run','--no-default-browser-check','--disable-background-networking',
               '--disable-extensions','--disable-component-update','--disable-sync','--disable-gpu',
               '--user-data-dir='+str(profile),'--window-size='+size,'--hide-scrollbars','--virtual-time-budget=1200',
               '--screenshot='+str(Path('diagnostic/report_'+dest+'.png').resolve()),report]
        x=subprocess.run([chrome,*check],capture_output=True,text=True,timeout=40)
        if x.returncode:raise RuntimeError(x.stderr[-600:])
        print(dest,x.stderr[-180:])
