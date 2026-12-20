"""Route only the requested evaluation port through the user's SSH master."""
from contextlib import contextmanager
import os, socket, subprocess, time
from pathlib import Path
import requests
MASTER=['ssh','-x','-o','ControlPath=~/.ssh/cm-%C','-o','BatchMode=yes','-o','ConnectTimeout=15']
HOST='lovelace'
def control(op, spec=None):
    args=MASTER+['-O',op]+(['-L',spec] if spec else [])+[HOST]
    return subprocess.run(args,capture_output=True,text=True,timeout=25)

@contextmanager
def evaluation_tunnel(node,port):
    if not node.replace('-','').isalnum() or not str(port).isdigit() or not 0<int(port)<65536:
        raise ValueError('Invalid evaluation endpoint')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        local=sock.getsockname()[1]
    spec=f'127.0.0.1:{local}:{node}:{port}'
    mux=control('check').returncode==0
    proc=None
    if mux:
        # The control client exits successfully once the existing master has the forward.
        r=control('forward',spec)
        if r.returncode:raise RuntimeError('Failed to request SSH forward: '+r.stderr[-300:])
    else:
        proc=subprocess.Popen(MASTER+['-S','none','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-N','-L',spec,HOST])
    try:
        for _ in range(200):
            if proc and proc.poll() is not None:raise RuntimeError('Standalone SSH tunnel exited')
            with socket.socket() as probe:
                probe.settimeout(.2)
                if probe.connect_ex(('127.0.0.1',local))==0:break
            time.sleep(.1)
        else:raise RuntimeError('SSH forward was not listening')
        yield f'http://127.0.0.1:{local}/v1'
    finally:
        if mux:
            result=control('cancel',spec)
            if result.returncode:print('Forward cleanup:',result.stderr[-160:],flush=True)
        elif proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()

def wait_for_models(url,key,timeout=1200,check=None):
    names={'qwen-base','qwen-archive','qwen-short'}
    until=time.monotonic()+timeout
    error='Starting'
    with requests.Session() as session:
        session.trust_env=False
        while time.monotonic()<until:
            if check:check()
            try:
                response=session.get(url+'/models',headers={'Authorization':'Bearer '+key},timeout=10)
                if response.status_code==401:raise RuntimeError('Evaluation server requires a fresh token')
                response.raise_for_status()
                found={m['id'] for m in response.json()['data']}
                if names<=found:return
                error='Missing models: '+str(sorted(names-found))
            except (requests.RequestException,ValueError,KeyError) as exc:error=type(exc).__name__
            time.sleep(5)
    raise RuntimeError('Model endpoint not ready: '+error)
