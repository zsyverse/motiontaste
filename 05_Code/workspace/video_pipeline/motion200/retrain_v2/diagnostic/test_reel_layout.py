"""Take the real browser output of the local player, paused at frame 105 after all five seek operations."""
import os, tempfile, threading, subprocess
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
root=Path(__file__).resolve().parents[1]
os.chdir(root)
chrome='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
# A tiny test-only resource holds the screenshot until all codecs have reached the desired frame.
done=threading.Event()
script="""<img src="/barrier" alt="" hidden><script>
document.addEventListener('DOMContentLoaded',async()=>{
 const vv=[...document.querySelectorAll('video')]
 await Promise.all(vv.map(v=>v.readyState>1?Promise.resolve():new Promise(ok=>v.addEventListener('loadeddata',ok,{once:true}))))
 const drawn=vv.map(v=>new Promise(ok=>{
   function render(now,md){if(Math.abs(md.mediaTime-3.5)<.04)ok();else v.requestVideoFrameCallback(render)}
   v.requestVideoFrameCallback(render)
 }))
 const all=vv.map(v=>new Promise(ok=>v.addEventListener('seeked',ok,{once:true})))
 const seek=document.getElementById('pos')
 seek.value='105';seek.dispatchEvent(new Event('input'))
 await Promise.all(all);await Promise.all(drawn)
 if(!vv.every(v=>v.paused&&!v.seeking&&v.readyState>=2&&Math.abs(v.currentTime-3.5)<.02))throw Error('seeking failed')
 const peaks=vv.map(v=>{
   const c=document.createElement('canvas');c.width=270;c.height=480
   let ctx=c.getContext('2d');ctx.drawImage(v,0,0,c.width,c.height)
   let pixels=ctx.getImageData(0,0,c.width,c.height).data
   let bright=0
   for(let i=0;i<pixels.length;i+=4)if(pixels[i]>125)bright++
   // For a PNG export, flatten the paused frame instead of using the first frame of the GPU video overlay.
   const canvas=document.createElement('canvas')
   canvas.width=v.videoWidth;canvas.height=v.videoHeight
   canvas.getContext('2d').drawImage(v,0,0)
   canvas.style.cssText='display:block;width:100%;height:'+getComputedStyle(v).height+';object-fit:contain;background:#080d17'
   v.style.display='none';v.after(canvas)
   return bright
 })
 setTimeout(()=>fetch('/ready?'+peaks.join(',')),400)
})</script>"""
body=Path('agent_reel.html').read_text().replace('</body>',script+'</body>').encode()
class Server(BaseHTTPRequestHandler):
    def do_GET(self):
        data=b''
        if self.path=='/':data=body
        elif self.path=='/barrier':done.wait(12)
        elif self.path.startswith('/ready?'):print('Bright pixel counts',self.path[7:]);done.set()
        elif self.path=='/phone':data=b'<html><body style="margin:0;background:#999"><iframe style="border:none" width="390" height="844" src="/"></iframe></body></html>'
        self.send_response(200 if data else 204)
        self.send_header('Content-Type','text/html; charset=utf-8')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        if data:self.wfile.write(data)
    def log_message(self,*a):return
with tempfile.TemporaryDirectory(prefix='motion200-qc-') as temp, ThreadingHTTPServer(('127.0.0.1',0),Server) as server:
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        for size,dest in [('1470,936','wide'),('390,844','phone')]:
            done.clear()
            profile=Path(temp)/dest
            report='http://127.0.0.1:'+str(server.server_port)+('/phone' if dest=='phone' else '/')
            target=Path('diagnostic/reel_'+dest+'.png').resolve()
            check=['--headless=new','--no-first-run','--no-default-browser-check','--disable-background-networking',
                   '--disable-extensions','--disable-component-update','--disable-sync','--disable-gpu',
                   '--user-data-dir='+str(profile),'--window-size='+size,'--hide-scrollbars','--run-all-compositor-stages-before-draw',
                   '--screenshot='+str(target),report]
            x=subprocess.run([chrome,*check],capture_output=True,text=True,timeout=40)
            if x.returncode or not done.is_set():raise RuntimeError(x.stderr[-600:])
            print(dest, target.stat().st_size, 'verified seek to frame 105')
    finally:
        server.shutdown()
        thread.join()
