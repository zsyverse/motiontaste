"""给沙箱里的 Codex 用的渲染服务（Codex 沙箱里起不了 Chrome）。

只渲染 BATCH 目录下的直接子目录，默认一次一个请求（串行，省内存；RENDER_PARALLEL 可调）。
  python3 codex_render_server.py <batch dir>      # 监听 127.0.0.1:8766（环境变量 RENDER_PORT 可改）
请求：GET /render?task=<子目录名>&frames=0,90,300   或   &frames=full
      GET /audit?task=<子目录名>    （按数据格式交付的验收：contract_tools.py audit）
"""
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

BATCH = Path(sys.argv[1]).resolve()
RENDER = Path(os.environ.get("VIDEO_PIPELINE_ROOT") or Path(__file__).resolve().parents[2] / "video_pipeline") / "renderer/render_final.mjs"
TOOLS = Path(__file__).resolve().parent / "contract_tools.py"
PORT = int(os.environ.get("RENDER_PORT", "8766"))
# 同时渲染几条：默认 1（16 GB 的机器上并行渲染会崩）；内存大的服务器用环境变量 RENDER_PARALLEL 调大
# 运行中想改：把数字写进本脚本同目录的 RENDER_PARALLEL 文件（优先于环境变量，几秒内生效，不用重启）
_LIMIT_FILE = Path(__file__).resolve().parent / "RENDER_PARALLEL"


def _limit() -> int:
    try:
        return max(1, int(_LIMIT_FILE.read_text().strip()))
    except (OSError, ValueError):
        return int(os.environ.get("RENDER_PARALLEL", "1"))


class _Slots:
    """同时最多 _limit() 个渲染；上限可在运行中改。"""

    def __init__(self):
        self.cv, self.busy = threading.Condition(), 0

    def __enter__(self):
        with self.cv:
            while self.busy >= _limit():
                self.cv.wait(timeout=3)
            self.busy += 1

    def __exit__(self, *a):
        with self.cv:
            self.busy -= 1
            self.cv.notify_all()


LOCK = _Slots()


def _workspace(task: str) -> Path | None:
    """任务的工作区：先在本批次里找；找不到再到同级的其他批次目录里找（上一批加开的 Codex 还没收尾时，
    换到下一批的渲染服务也能接着给它们渲染）。任务名不能带路径。"""
    if not task or "/" in task or task.startswith("."):
        return None
    d = BATCH / task
    if (d / "contract.json").exists():
        return d
    for other in sorted(BATCH.parent.glob("batch_*")):
        if (other / task / "contract.json").exists():
            return other / task
    return None


def _take_over_port() -> None:
    """同一端口上还有上一批的渲染服务在跑就让它退出（进程号记在 render_server_<端口>.pid），再自己记上。"""
    import signal
    import time
    pidfile = Path(__file__).resolve().parent / f"render_server_{PORT}.pid"
    try:
        old = int(pidfile.read_text().strip())
        cmd = Path(f"/proc/{old}/cmdline").read_bytes().decode(errors="ignore") if Path("/proc").exists() else "codex_render_server"
        if old != os.getpid() and "codex_render_server" in cmd:
            os.kill(old, signal.SIGTERM)
            time.sleep(2)
    except (OSError, ValueError):
        pass
    pidfile.write_text(str(os.getpid()))


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        task, frames = q.get("task", ""), q.get("frames", "")
        d = _workspace(task)
        if u.path == "/audit" and d is not None and d.is_dir() and (d / "contract.json").exists():
            with LOCK:
                r = subprocess.run([sys.executable, str(TOOLS), "audit", str(d)],
                                   capture_output=True, text=True, timeout=1800)
            body = (r.stdout + r.stderr)[-8000:].encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        ok_frames = frames == "full" or (frames and all(x.strip().isdigit() for x in frames.split(",")))
        if u.path != "/render" or d is None or not d.is_dir() or not ok_frames:
            self.send_error(400, "bad request")
            return
        cmd = ["node", str(RENDER), "--project", str(d), "--out", str(d / "out/final.mp4"),
               "--report", str(d / "out/render_report.json")]
        if frames != "full":
            cmd += ["--smoke-frames", frames, "--smoke-dir", str(d / "out/stills"), "--smoke-only"]
        with LOCK:
            # 在 video_pipeline/ 下运行：Remotion 按当前目录找 node_modules/.remotion 里的浏览器，别处运行会重新下载
            for _ in range(3):  # 网络盘负载高时 webpack 打包偶发崩溃（与代码无关），重试
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=RENDER.parent.parent)
                if r.returncode == 0 or not any(k in r.stdout + r.stderr for k in ("webpack/lib/FileSystemInfo.js", "webpack/lib/util/hash/wasm-hash.js")):
                    break
        out = (r.stdout + r.stderr)
        out = "\n".join(l for l in out.splitlines() if "DeprecationWarning" not in l and "trace-deprecation" not in l)
        body = f"exit={r.returncode}\n{out[-6000:]}\n".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    _take_over_port()
    print(f"render server for {BATCH} on 127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer.allow_reuse_address = True
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
