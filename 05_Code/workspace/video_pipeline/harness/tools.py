"""6 个工具的执行。全部在本进程里做：校验和验收调 pipeline.contract，渲染调 renderer/render_final.mjs，不依赖任何外部服务。

`run` 的命令名和输出格式与训练样本里的一致（./compile.sh、./validate.sh、./audit.sh、./check.sh <帧|full>）；
这些只是命令的名字，工作区里没有对应的脚本文件。
"""
import json
import re
import shutil
import subprocess
import threading
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from pipeline.contract import audit, check_imports, compile_plan, contract_of, format_gate, install_media, tsc_check, validate, workspace_media

from .task import ROOT
from . import quality
from .feedback import deliverable, diagnose, literal_color_errors
from .protocol import WRITABLE

READABLE = re.compile(r"^(video_plan\.json|src/[\w.-]+\.(?:tsx?|css))$")
COMMAND = re.compile(r"^\./(compile|validate|audit)\.sh$|^\./check\.sh (full|\d+(?:,\d+)*)$")
IMAGE = re.compile(r"^out/[\w./-]+\.(?:jpe?g|png)$")
RENDER_LOCK = threading.Lock()  # 渲染和验收一次只做一个：并行时量测结果不稳定，也省内存


class Workspace:
    studio = False
    tools = {"write_file", "edit_file", "run", "read_file", "view_images", "finish"}

    def __init__(self, d: Path, max_images: int):
        self.d, self.max_images = d.resolve(), max_images
        self.snaps = d / "trace/snaps"
        self.snaps.mkdir(parents=True, exist_ok=True)
        self.seq = max((int(p.name.split("_", 1)[0]) for p in self.snaps.iterdir()
                        if re.match(r"^[0-9]+_", p.name)), default=0)

    @contextmanager
    def local_build(self, artifacts=()):
        """Build external output directories under the project's known dependency tree."""
        if self.d.is_relative_to(ROOT):
            yield self
            return
        cache = ROOT / ".cache"
        cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="build-", dir=cache) as tmp:
            local = Path(tmp)
            for sub in ("src", "public", "out"):
                (local / sub).mkdir()
            for name in ("contract.json", "video_plan.json", "package.json", "task.json"):
                src = self.d / name
                if src.is_file() and not src.is_symlink():
                    shutil.copyfile(src, local / name)
            for src in (self.d / "src").iterdir():
                if src.is_file() and not src.is_symlink() and src.suffix in (".ts", ".tsx", ".css"):
                    shutil.copyfile(src, local / "src" / src.name)
            if artifacts:
                install_media(local, workspace_media(self.d), self.d / "public")
            yield type(self)(local, self.max_images)
            for name in artifacts:
                target, source = self.d / "out" / name, local / "out" / name
                if target.is_symlink():
                    raise ValueError("A build artifact cannot be a symlink.")
                if name in ("audit", "stills"):
                    target.mkdir(exist_ok=True)
                    for old in target.glob("frame_*.*"):
                        old.unlink()
                    for frame in source.glob("frame_*.*"):
                        shutil.copyfile(frame, target / frame.name)
                elif source.is_file():
                    shutil.copyfile(source, target)
                elif name.endswith(".json"):
                    target.unlink(missing_ok=True)

    def execute(self, name: str, a: dict) -> dict:
        """执行一个工具调用，返回 {"result": 文本} 或 {"images": [{path, snap}]}；finish 成功时返回 {}。"""
        if not isinstance(name, str) or name not in self.tools:
            return {"result": "error: unknown tool. Available: " + ", ".join(sorted(self.tools))}
        try:
            return getattr(self, "_" + name)(a)
        except Exception as e:  # noqa: BLE001  工具内部出错也当成结果返回，不让整条运行中断
            return {"result": f"error: {type(e).__name__}: {str(e)[:300]}"}

    def _write_file(self, a: dict) -> dict:
        if not WRITABLE.fullmatch(str(a["path"])):
            return {"result": f"error: {a['path']} is not a file you may write"}
        deliverable(self.d, a["path"]).write_text(str(a["content"]), encoding="utf-8")
        return {"result": "ok"}

    def _edit_file(self, a: dict) -> dict:
        if not WRITABLE.fullmatch(str(a["path"])):
            return {"result": f"error: {a['path']} is not a file you may write"}
        f = deliverable(self.d, a["path"])
        cur = f.read_text(encoding="utf-8") if f.exists() else ""
        n = cur.count(a["old"]) if a["old"] else 0
        if n != 1:
            return {"result": f"error: `old` occurs {n} times in {a['path']} (must be exactly once); nothing changed"}
        f.write_text(cur.replace(a["old"], str(a["new"]), 1), encoding="utf-8")
        return {"result": "ok"}

    def _read_file(self, a: dict) -> dict:
        path = str(a["path"])
        f = self.d / path
        if not READABLE.fullmatch(path) or not f.is_file() or f.resolve() != self.d.resolve() / path:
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
            errs = self.compile_errors()
            out = "OK: src/theme.ts and src/Root.tsx generated from video_plan.json" if not errs else "FAILED:\n" + "\n".join(f"- {e}" for e in errs)
        elif script == "validate":
            errs = self.validation_errors()
            out = "OK" if not errs else "FAILED:\n" + "\n".join(f"- {e}" for e in errs)
        elif script == "audit":
            out = format_gate(self.audit())
        else:
            out = self.render(frames)
        # 本机的绝对路径不给模型看：工作区内的改成相对路径，其余的去掉 video_pipeline 之前的部分
        out = out.replace(str(self.d) + "/", "").replace(str(ROOT) + "/", "")
        return {"result": out.strip()[:6000] or "(no output)"}

    def compile_errors(self):
        target, w, h = contract_of(self.d)
        try:
            plan, errors = compile_plan(self.d, target, w, h)
            if self.studio and not errors:
                total = plan["meta_canvas"]["total_duration_s"]
                if round(total * 30) != round(target * 30):
                    return [f"Shot durations add up to {total}s. Adjust duration_s to exactly {target:g}s (minimum 1.5s per shot)."]
            return errors
        except (TypeError, ValueError, AttributeError, KeyError, IndexError, OverflowError, RecursionError):
            return ["Invalid video_plan.json structure. Use a JSON object, arrays of segments and shots, numeric durations and valid design tokens."]

    def validation_errors(self):
        errors = self.compile_errors()
        if errors:
            return errors
        if self.studio and not (self.d / "src/Shared.tsx").is_file():
            return ["src/Shared.tsx is missing. Use export {}; if self-contained."]
        return self.code_errors()

    def code_errors(self, complete=True):
        checks = (validate(self.d, *contract_of(self.d)) if complete else
                  check_imports(self.d / "src/Shared.tsx", {"./theme"}))
        if not self.studio:
            return checks or self.type_errors()
        # Surface independent issues together. A repair for one issue shouldn't
        # require another model turn just to discover the next compiler failure.
        types = self.type_errors(complete)[:8]
        if not checks and not types:
            # A literal in a comment or unused helper cannot by itself invalidate a movie.
            # The preview will surface an actual interpolation failure.
            return []
        colors = literal_color_errors(self.d, shared_only=not complete)
        return checks[:3] + types + colors[:3]

    def audit(self):
        if not self.d.is_relative_to(ROOT):
            with self.local_build(("audit", "audit_render.json", "layout_probe.json", "layout_report.json",
                                   "quality_gate.json")) as local:
                return local.audit()
        out = self.d / "out"
        for name in ("layout_probe.json", "layout_report.json", "audit_render.json", "quality_gate.json"):
            (out / name).unlink(missing_ok=True)
        try:
            with RENDER_LOCK:
                gate = audit(self.d)
            if self.studio:
                _, w, h = contract_of(self.d)
                gate = quality.preview(self.d, gate, w, h)
                if any("Non-numeric strings" in msg for msg in gate.get("reasons", [])):
                    gate["reasons"][:0] = literal_color_errors(self.d)[:3]
        except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as exc:
            gate = {"verdict": "reject", "reasons": ["Preview check failed: " + str(exc)[:400]]}
        (out / "quality_gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=1))
        return gate

    def type_errors(self, complete=True) -> list[str]:
        """宽松的 TypeScript 检查：未定义的名字、对不上的导入和参数，几秒就能发现，不用等到渲染。"""
        if not self.d.is_relative_to(ROOT):
            with self.local_build() as local:
                return local.type_errors(complete)
        src = self.d / "src"
        files = [src / "theme.ts", src / "Shared.tsx"]
        if complete:
            files.extend(sorted(src.glob("Segment_*.tsx")))
        if self.studio and complete and (src / "Root.tsx").exists():
            files.append(src / "Root.tsx")
        ok, out = tsc_check([f for f in files if f.is_file()])
        if ok:
            return []
        errors = []
        for line in out.splitlines():
            if "error TS" in line:
                errors.append(line[line.rfind("src/"):] if "src/" in line else line[:450])
            elif errors and len(errors[-1]) < 360:
                errors[-1] += " " + line.strip()[:240]
        return errors[:8] or ["TypeScript check did not complete: " + (out[:320] or "unknown failure")]

    def render(self, frames: str) -> str:
        """渲染指定帧到 out/stills/，或 full 渲染 out/final.mp4。输出第一行是 exit=<返回码>。"""
        if not self.d.is_relative_to(ROOT):
            with self.local_build(("final.mp4" if frames == "full" else "stills", "render_report.json")) as local:
                return local.render(frames).replace(str(local.d), str(self.d))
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
        bad = [p for p in paths if not IMAGE.fullmatch(p) or ".." in p or not (self.d / p).is_file()
               or (self.d / p).resolve() != self.d.resolve() / p]
        if bad:
            return {"result": f"error: no such image: {bad}"}
        return {"images": [self._snapshot(p, (self.d / p).read_bytes()) for p in paths]}

    def _snapshot(self, path, data):
        """Pin the exact observed image, independently of mutable render directories."""
        if self.snaps.resolve() != self.d / "trace/snaps":
            raise ValueError("Unsafe trace snapshot directory")
        self.seq += 1
        snap = f"{self.seq:05d}_{path.replace('/', '__')}"
        with (self.snaps / snap).open("xb") as f:
            f.write(data)
        return {"path": path, "snap": "snaps/" + snap}

    def _finish(self, a: dict) -> dict:
        v = self.verify()
        if v["accepted"] or (v["rendered"] and v["verdict"] == "review"):
            return {}
        return {"result": "error: delivery failed clean verification.\n" + v["report"]}

    def withdraw(self):
        """A previous artifact is no longer current after a change or failed verification."""
        for name in ("final.mp4", "review.mp4"):
            old = self.d / "out" / name
            if old.is_file():
                dest = self.d / "trace/withdrawn"
                dest.mkdir(exist_ok=True)
                old.replace(dest / f"{time.time_ns()}-{name}")

    def unsubmitted(self):
        self.withdraw()
        return {"accepted": False, "rendered": False, "verdict": "unsubmitted",
                "report": "No successful finish. No final video published."}

    def verify(self) -> dict:
        """Rebuild in a unique directory. Only deliver an artifact from this verified run."""
        self.withdraw()
        out = self.d / "out"
        (out / "quality_gate.json").unlink(missing_ok=True)
        v = {"accepted": False, "rendered": False, "verdict": "reject"}
        gate = {"verdict": "reject", "reasons": ["video_plan.json is missing"]}
        cache = ROOT / ".cache"
        cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="verify-", dir=cache) as tmp:
            clean = Path(tmp)
            try:
                if deliverable(self.d, "video_plan.json").is_file():
                    gate = self._verify_clean(clean)
                if gate["verdict"] in ("accept", "review") and (clean / "out/final.mp4").is_file():
                    name = "review.mp4" if self.studio and gate["verdict"] == "review" else "final.mp4"
                    staging = out / (name + ".pending")
                    try:
                        shutil.copyfile(clean / "out/final.mp4", staging)
                        staging.replace(out / name)
                    finally:
                        staging.unlink(missing_ok=True)
                    v.update(rendered=True, accepted=name == "final.mp4", artifact="out/" + name)
                elif gate["verdict"] != "reject":
                    gate = {"verdict": "reject", "reasons": ["Render did not produce an MP4."]}
            except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
                gate = {"verdict": "reject", "reasons": ["Verification failed: " + str(exc)[:400]]}
            gate = json.loads(json.dumps(gate, ensure_ascii=False).replace(str(clean) + "/", "").replace(str(ROOT) + "/", ""))
        report = format_gate(gate)
        v.update(verdict=gate["verdict"], report=diagnose(self.d, report) if self.studio else report[:6000])
        (out / "quality_gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=1))
        self.verification = v
        return v

    def _clean_workspace(self, clean):
        """Rebuild from deliverables and task inputs, with no cached generated sources or outputs."""
        for sub in ("src", "public", "out"):
            (clean / sub).mkdir()
        for rel in ("package.json", "contract.json"):
            shutil.copyfile(self.d / rel, clean / rel)
        if (self.d / "task.json").is_file():
            shutil.copyfile(self.d / "task.json", clean / "task.json")
        for rel in ("index.ts", "style.css"):
            shutil.copyfile(ROOT / "renderer/template" / rel, clean / "src" / rel)
        install_media(clean, workspace_media(self.d), self.d / "public")
        files = ["video_plan.json", "src/Shared.tsx"] + ["src/" + f.name for f in sorted((self.d / "src").glob("Segment_*.tsx"))]
        for rel in files:
            f = deliverable(self.d, rel)
            if f.is_file():
                shutil.copyfile(f, clean / rel)
        return type(self)(clean, 0)

    def _verify_clean(self, clean):
        verifier = self._clean_workspace(clean)
        errors = verifier.validation_errors()
        if errors:
            return {"verdict": "reject", "reasons": errors}
        gate = verifier.audit()
        if gate["verdict"] not in ("accept", "review"):
            return gate
        result = verifier.render("full")
        movie = clean / "out/final.mp4"
        if not result.startswith("exit=0\n") or not movie.is_file():
            quality.issue(gate, "render_failed", "Full render failed: " + result[-950:])
            return gate
        if self.studio:
            total, width, height = contract_of(clean)
            quality.movie(movie, gate, width, height, round(total * 30))
        return gate
