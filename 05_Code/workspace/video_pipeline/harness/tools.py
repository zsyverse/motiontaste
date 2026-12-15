"""6 个工具的执行。全部在本进程里做：校验和验收调 pipeline.contract，渲染调 renderer/render_final.mjs，不依赖任何外部服务。

`run` 的命令名和输出格式与训练样本里的一致（./compile.sh、./validate.sh、./audit.sh、./check.sh <帧|full>）；
这些只是命令的名字，工作区里没有对应的脚本文件。
"""
import json
import re
import shutil
import subprocess
import threading
from pathlib import Path

from pipeline.contract import audit, compile_plan, contract_of, format_gate, install_media, validate, workspace_media

from .task import ROOT

WRITABLE = re.compile(r"^(video_plan\.json|src/Shared\.tsx|src/Segment_\d+\.tsx)$")
READABLE = re.compile(r"^(video_plan\.json|src/[\w.-]+\.(?:tsx?|css))$")
COMMAND = re.compile(r"^\./(compile|validate|audit)\.sh$|^\./check\.sh (full|\d+(?:,\d+)*)$")
IMAGE = re.compile(r"^out/[\w./-]+\.(?:jpe?g|png)$")
RENDER_LOCK = threading.Lock()  # 渲染和验收一次只做一个：并行时量测结果不稳定，也省内存


class Workspace:
    def __init__(self, d: Path, max_images: int):
        self.d, self.max_images = d, max_images
        self.snaps = d / "trace/snaps"
        self.snaps.mkdir(parents=True, exist_ok=True)
        self.seq = len(list(self.snaps.iterdir()))

    def execute(self, name: str, a: dict) -> dict:
        """执行一个工具调用，返回 {"result": 文本} 或 {"images": [{path, snap}]}；finish 成功时返回 {}。"""
        try:
            return getattr(self, "_" + name)(a)
        except Exception as e:  # noqa: BLE001  工具内部出错也当成结果返回，不让整条运行中断
            return {"result": f"error: {type(e).__name__}: {str(e)[:300]}"}

    def _write_file(self, a: dict) -> dict:
        if not WRITABLE.match(str(a["path"])):
            return {"result": f"error: {a['path']} is not a file you may write"}
        (self.d / a["path"]).write_text(str(a["content"]), encoding="utf-8")
        return {"result": "ok"}

    def _edit_file(self, a: dict) -> dict:
        if not WRITABLE.match(str(a["path"])):
            return {"result": f"error: {a['path']} is not a file you may write"}
        f = self.d / a["path"]
        cur = f.read_text(encoding="utf-8") if f.exists() else ""
        n = cur.count(a["old"]) if a["old"] else 0
        if n != 1:
            return {"result": f"error: `old` occurs {n} times in {a['path']} (must be exactly once); nothing changed"}
        f.write_text(cur.replace(a["old"], str(a["new"]), 1), encoding="utf-8")
        return {"result": "ok"}

    def _read_file(self, a: dict) -> dict:
        path = str(a["path"])
        f = self.d / path
        if not READABLE.match(path) or not f.is_file():
            return {"result": f"error: cannot read {path}: only video_plan.json and existing files under src/ can be read"}
        text = f.read_text(encoding="utf-8", errors="replace")
        return {"result": text if len(text) <= 20000 else text[:20000] + f"\n[... truncated, {len(text)} characters in total]"}

    def _run(self, a: dict) -> dict:
        m = COMMAND.match(str(a["command"]).strip())
        if not m:
            return {"result": f"error: command not allowed: {a['command']}"}
        script, frames = m.group(1), m.group(2)
        target, w, h = contract_of(self.d)
        if script == "compile":
            errs = compile_plan(self.d, target, w, h)[1]
            out = "OK: src/theme.ts and src/Root.tsx generated from video_plan.json" if not errs else "FAILED:\n" + "\n".join(f"- {e}" for e in errs)
        elif script == "validate":
            errs = validate(self.d, target, w, h)
            out = "OK" if not errs else "FAILED:\n" + "\n".join(f"- {e}" for e in errs)
        elif script == "audit":
            with RENDER_LOCK:
                out = format_gate(audit(self.d))[-8000:]
        else:
            out = self.render(frames)
        # 本机的绝对路径不给模型看：工作区内的改成相对路径，其余的去掉 video_pipeline 之前的部分
        out = out.replace(str(self.d) + "/", "").replace(str(ROOT) + "/", "")
        return {"result": out.strip()[-6000:] or "(no output)"}

    def render(self, frames: str) -> str:
        """渲染指定帧到 out/stills/，或 full 渲染 out/final.mp4。输出第一行是 exit=<返回码>。"""
        cmd = ["node", str(ROOT / "renderer/render_final.mjs"), "--project", str(self.d), "--out", str(self.d / "out/final.mp4"),
               "--report", str(self.d / "out/render_report.json")]
        if frames != "full":
            cmd += ["--smoke-frames", frames, "--smoke-dir", str(self.d / "out/stills"), "--smoke-only"]
        for attempt in range(3):
            with RENDER_LOCK:
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=ROOT)
                except subprocess.TimeoutExpired:
                    return "exit=124\nrender timed out"
            # 打包器偶发的内部崩溃（webpack wasm-hash）与模型写的代码无关：重试，不把它当成渲染失败发给模型
            if r.returncode == 0 or "wasm-hash.js" not in r.stdout + r.stderr:
                break
        out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "DeprecationWarning" not in l and "trace-deprecation" not in l)
        out = f"exit={r.returncode}\n{out[-6000:]}"
        if frames != "full" and r.returncode == 0:
            # 写出了哪些图要告诉模型：超出片长的帧号不会渲染，out/stills/ 每次渲染前也会清空
            names = sorted(f.name for f in (self.d / "out/stills").glob("frame_*.*"))
            out += "\nstills in out/stills/: " + (", ".join(names) or "none")
        return out

    def _view_images(self, a: dict) -> dict:
        paths = [str(p) for p in a["paths"]] if isinstance(a["paths"], list) else []
        if not paths or len(paths) > self.max_images:
            return {"result": f"error: give 1 to {self.max_images} image paths per call"}
        bad = [p for p in paths if not IMAGE.match(p) or ".." in p or not (self.d / p).is_file()]
        if bad:
            return {"result": f"error: no such image: {bad}"}
        imgs = []
        for p in paths:
            self.seq += 1
            snap = f"{self.seq:05d}_{p.replace('/', '__')}"
            (self.snaps / snap).write_bytes((self.d / p).read_bytes())  # 存下模型当时看到的那一版
            imgs.append({"path": p, "snap": "snaps/" + snap})
        return {"images": imgs}

    def _finish(self, a: dict) -> dict:
        v = self.verify()
        if v["accepted"]:
            return {}
        return {"result": "error: the delivery was re-checked in a clean directory, from your files alone, and was not accepted:\n" + v["report"]}

    def verify(self) -> dict:
        """提交不直接信任（做法来自 Video-Coder 的执行框架）：只拿交付的文件（规划、Shared、各段），在干净目录里
        从头编译、检查格式、验收、渲染成片；全部通过才接受，并以这次重渲染的成片为准。结果记在 self.verification。"""
        clean = self.d / "verify"
        shutil.rmtree(clean, ignore_errors=True)
        files = [f for f in [self.d / "video_plan.json", self.d / "src/Shared.tsx", *sorted((self.d / "src").glob("Segment_*.tsx"))] if f.exists()]
        v = {"accepted": False, "verdict": "none", "rendered": False, "report": "nothing was delivered: video_plan.json is missing"}
        if (self.d / "video_plan.json").exists():
            for sub in ("src", "public", "out"):
                (clean / sub).mkdir(parents=True)
            for name in ("package.json", "contract.json", "src/index.ts", "src/style.css"):
                shutil.copy(self.d / name, clean / name)
            install_media(clean, workspace_media(self.d), self.d / "public")  # 题目自带的图片（纯文字题目没有）
            for f in files:
                shutil.copy(f, clean / f.relative_to(self.d))
            target, w, h = contract_of(clean)
            errs = compile_plan(clean, target, w, h)[1] or validate(clean, target, w, h)
            if errs:
                v["report"] = "FAILED:\n" + "\n".join(f"- {e}" for e in errs)
            else:
                with RENDER_LOCK:
                    gate = audit(clean)
                v["verdict"], v["report"] = gate["verdict"], format_gate(gate)[-6000:]
                if gate["verdict"] != "reject":  # REVIEW 可以交：任务说明允许模型把 should-fix 判为误报
                    out = Workspace(clean, 0).render("full")
                    v["rendered"] = out.startswith("exit=0") and (clean / "out/final.mp4").exists()
                    if not v["rendered"]:
                        v["report"] = "full render failed:\n" + out.replace(str(clean) + "/", "")[-3000:]
                v["accepted"] = v["rendered"]
            if v["rendered"]:
                shutil.copy(clean / "out/final.mp4", self.d / "out/final.mp4")
            if (clean / "out/quality_gate.json").exists():
                shutil.copy(clean / "out/quality_gate.json", self.d / "out/quality_gate.json")
        if not v["rendered"] and (self.d / "out/final.mp4").exists():
            (self.d / "out/final.mp4").unlink()  # 没通过重跑的成片不留，免得被当成结果
        shutil.rmtree(clean, ignore_errors=True)
        self.verification = v
        return v
