"""推理流水线 v2：规划 → 编译 → Shared → 逐段 → 静帧 + 验收 → 修改若干轮 → 成片。

和造训练数据的格式一一对应（提示词都来自 pipeline/contract.py 和 planner_v1.PLANNER_SYSTEM_PROMPT）。
每一步是一次独立调用，只带这一步需要的输入，不累积对话历史；步骤之间靠文件传递。

  python3 -m pipeline.run_v2 --prompt "..." --project-dir project_x --width 1920 --height 1080 --duration 20 \
      --model qwen3.5-9b            # 或 MiniMax-M4 / codex-gpt-6.2-sol
  python3 -m pipeline.run_v2 --resume --project-dir project_x ...   # 沿用已有的规划 / Shared / 各段，从缺的那步接着做

产物：video_plan.json、src/*.tsx、out/final.mp4、out/quality_gate.json、run_summary.json、llm_calls/（每次调用的完整输入输出）。
"""
import argparse
import base64
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

from . import llm
from .contract import (
    PIPELINE_ROOT, apply_ops, audit, build_revise_messages, build_segment_messages, build_shared_messages,
    check_imports, compile_plan, format_gate, install_media, task_media, tsc_check, validate, workspace_media,
)
from .planner_v1 import PLANNER_SYSTEM_PROMPT, build_planner_user_input
from .shared_coder import _extract_code

VERDICT_RANK = {"reject": 0, "review": 1, "accept": 2}
DELIVERABLE = re.compile(r"^(video_plan\.json|src/Shared\.tsx|src/Segment_\d+\.tsx)$")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def setup_workspace(ws: Path, width: int, height: int, duration: int, media: list[dict] | None = None, assets_root: str = "") -> None:
    (ws / "src").mkdir(parents=True, exist_ok=True)
    (ws / "out").mkdir(exist_ok=True)
    (ws / "public").mkdir(exist_ok=True)
    for f in ("index.ts", "style.css"):
        shutil.copy(PIPELINE_ROOT / "renderer/template" / f, ws / "src" / f)
    (ws / "package.json").write_text('{"name":"video-v2","private":true,"type":"module"}')
    install_media(ws, media or [], Path(assets_root))  # 题目自带的图片（I2V）拷进 public/
    (ws / "contract.json").write_text(json.dumps({"duration_s": duration, "width": width, "height": height, **({"assets": media} if media else {})}))


def fit_durations(plan: dict, target: float) -> None:
    """镜头时长之和按比例调到正好等于目标时长（确定性纠正，不打回模型）。"""
    shots = [sh for seg in plan.get("segments") or [] for sh in seg.get("shots") or [] if isinstance(sh, dict)]
    durs = []
    for sh in shots:
        try:
            durs.append(max(0.5, float(sh.get("duration_s", 3.0))))
        except (TypeError, ValueError):
            durs.append(3.0)
    total = sum(durs)
    if not shots or abs(total - target) < 0.01:
        return
    scaled = [round(d * target / total, 2) for d in durs]
    scaled[-1] = round(scaled[-1] + target - sum(scaled), 2)
    for sh, d in zip(shots, scaled):
        sh["duration_s"] = d


def call(messages: list[dict], model: str, tag: str, max_tokens: int, **meta) -> str:
    text, truncated = llm.chat_completion_ex(messages, model=model, temperature=0.4, max_tokens=max_tokens, tag=tag, meta=meta)
    if truncated:
        log(f"  {tag}: output truncated at max_tokens")
    return text


def step_plan(ws: Path, prompt: str, w: int, h: int, dur: int, model: str, attempts: int) -> dict:
    media = workspace_media(ws)
    if media:  # 带图片的题目：规划的输入里列出图片并附上图片本身（和训练样本一致）
        user = [{"type": "text", "text": build_planner_user_input(prompt, task_mode="I2V", width=w, height=h, fps=30, target_duration_s=dur, media_assets=media)}]
        for m in media:
            f = ws / "public" / m["sandbox_path"]
            mime = "image/png" if f.suffix.lower() == ".png" else "image/jpeg"
            user.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(f.read_bytes()).decode()}"}})
    else:
        user = build_planner_user_input(prompt, width=w, height=h, fps=30, target_duration_s=dur)
    msgs = [{"role": "system", "content": PLANNER_SYSTEM_PROMPT}, {"role": "user", "content": user}]
    errs: list[str] = []
    for k in range(1, attempts + 1):
        reply = call(msgs, model, "v2_plan", 16384, attempt=k)
        try:
            raw = llm.extract_json_object(reply)
        except Exception as e:  # noqa: BLE001
            errs = [f"not valid JSON: {e}"]
            raw = None
        if raw is not None:
            fit_durations(raw, dur)
            (ws / "video_plan.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1))
            _, errs = compile_plan(ws, dur, w, h)
            if not errs:
                log(f"plan ok (attempt {k}): {len(raw['segments'])} segments, "
                    f"{sum(len(s['shots']) for s in raw['segments'])} shots")
                return raw
        log(f"plan attempt {k} failed: {errs[:3]}")
        msgs = msgs[:2] + [{"role": "assistant", "content": reply},
                           {"role": "user", "content": "The plan failed validation:\n" + "\n".join(f"- {e}" for e in errs[:8])
                            + "\nOutput the corrected complete plan JSON."}]
    raise RuntimeError(f"plan failed after {attempts} attempts: {errs[:3]}")


def write_code(ws: Path, rel: str, messages: list[dict], deps: list[Path], allowed_local: set[str],
               model: str, attempts: int, tag: str) -> str:
    """写一个代码文件：调用 → 取代码 → 导入规则 + 宽松类型检查；不过就带着报错重写。
    用完次数仍有类型错误时照样保留（能否渲染以后面的验收为准）。"""
    path = ws / rel
    msgs = list(messages)
    code = ""
    for k in range(1, attempts + 1):
        reply = call(msgs, model, tag, 16384, file=rel, attempt=k)
        code = _extract_code(reply)
        path.write_text(code)
        errs = check_imports(path, allowed_local)
        ok, out = tsc_check(deps + [path])
        if not ok:
            errs += [l for l in out.splitlines() if "error TS" in l][:8]
        if not errs:
            log(f"{rel} ok (attempt {k}, {len(code.splitlines())} lines)")
            return code
        log(f"{rel} attempt {k}: {len(errs)} problem(s), e.g. {errs[0][:140]}")
        msgs = list(messages) + [{"role": "assistant", "content": code},
                                 {"role": "user", "content": "This file has problems:\n" + "\n".join(f"- {e}" for e in errs)
                                  + f"\nOutput the corrected complete {rel}."}]
    log(f"{rel}: keeping the last version (problems remain; the render check decides)")
    return code


def pick_images(ws: Path, gate: dict, limit: int = 4) -> list[dict]:
    """修改步骤看的静帧：先取验收报了问题的帧，再按时间均匀补足。"""
    audit_dir = ws / "out/audit"
    frames = sorted(audit_dir.glob("frame_*.jpeg"))
    if not frames:
        return []
    flagged = []
    for line in (gate.get("hard") or []) + (gate.get("soft") or []):
        m = re.search(r"frame (\d+)", line)
        if m:
            f = audit_dir / f"frame_{int(m.group(1)):05d}.jpeg"
            if f.exists() and f not in flagged:
                flagged.append(f)
    rest = [frames[round(i * (len(frames) - 1) / max(1, limit - 1))] for i in range(limit)]
    chosen = list(dict.fromkeys(flagged + rest))[:limit]
    return [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(f.read_bytes()).decode()}}
            for f in chosen]


def deliverables(ws: Path) -> dict[str, str]:
    files = {"video_plan.json": (ws / "video_plan.json").read_text()}
    for f in sorted((ws / "src").glob("*.tsx")):
        rel = f"src/{f.name}"
        if DELIVERABLE.match(rel):
            files[rel] = f.read_text()
    return files


def parse_ops(reply: str) -> list[dict] | None:
    text = reply.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        return None
    try:
        ops = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return ops if isinstance(ops, list) else None


def step_revise(ws: Path, gate: dict, model: str, rounds: int, w: int, h: int, dur: int) -> tuple[dict, list[dict]]:
    history = []
    for r in range(1, rounds + 1):
        files = deliverables(ws)
        msgs = build_revise_messages(files, format_gate(gate), pick_images(ws, gate))
        reply = call(msgs, model, "v2_revise", 16384, round=r)
        ops = parse_ops(reply)
        if ops is None:
            log(f"revise round {r}: reply is not a JSON list of operations; stopping")
            history.append({"round": r, "result": "unparsable"})
            break
        if not ops:
            log(f"revise round {r}: model says nothing needs to change")
            history.append({"round": r, "result": "no_change"})
            break
        new_files, errs = apply_ops(files, ops)
        if errs:
            log(f"revise round {r}: {len(errs)} operation(s) could not be applied, e.g. {errs[0][:120]}")
        if new_files == files:
            history.append({"round": r, "result": "nothing_applied", "errors": errs})
            break
        for rel, content in new_files.items():
            (ws / rel).write_text(content)
        prev_gate = gate
        verrs = validate(ws, dur, w, h)
        gate = audit(ws) if not verrs else {"verdict": "reject", "reasons": verrs}
        log(f"revise round {r}: {len(ops)} op(s) → verdict {gate['verdict']} (was {prev_gate['verdict']})")
        if VERDICT_RANK[gate["verdict"]] < VERDICT_RANK[prev_gate["verdict"]]:
            for rel, content in files.items():
                (ws / rel).write_text(content)
            compile_plan(ws, dur, w, h)
            gate = audit(ws)
            log(f"revise round {r}: verdict got worse, reverted")
            history.append({"round": r, "result": "reverted", "ops": len(ops), "errors": errs})
            break
        history.append({"round": r, "result": "applied", "ops": len(ops), "errors": errs, "verdict": gate["verdict"]})
    return gate, history


def render_full(ws: Path) -> bool:
    out = ws / "out"
    r = subprocess.run(["node", str(PIPELINE_ROOT / "renderer/render_final.mjs"), "--project", str(ws),
                        "--out", str(out / "final.mp4"), "--report", str(out / "render_report.json")],
                       capture_output=True, text=True, timeout=3600, cwd=PIPELINE_ROOT)
    return r.returncode == 0 and (out / "final.mp4").exists()


def run(args: argparse.Namespace) -> dict:
    t0 = time.time()
    ws = Path(args.project_dir).resolve()
    if PIPELINE_ROOT not in ws.parents:
        raise SystemExit(f"project dir must be inside {PIPELINE_ROOT} (rendering looks up node_modules from there)")
    w, h, dur, model = args.width, args.height, args.duration, args.model
    setup_workspace(ws, w, h, dur, task_media(json.loads(args.assets) if args.assets else None), args.assets_root)
    llm.set_call_log(ws / "llm_calls")
    summary: dict = {"prompt": args.prompt, "model": model, "pipeline": "v2", "canvas": [w, h], "duration_s": dur}

    # 1. 规划
    if args.resume and (ws / "video_plan.json").exists() and not compile_plan(ws, dur, w, h)[1]:
        plan_raw = json.loads((ws / "video_plan.json").read_text())
        log("plan: reused")
    else:
        plan_raw = step_plan(ws, args.prompt, w, h, dur, model, args.max_attempts)
    plan_norm = json.loads((ws / "video_plan.normalized.json").read_text())
    theme = (ws / "src/theme.ts").read_text()
    theme_p = ws / "src/theme.ts"

    # 2. Shared
    shared_p = ws / "src/Shared.tsx"
    if not (args.resume and shared_p.exists()):
        write_code(ws, "src/Shared.tsx", build_shared_messages(plan_raw, theme), [theme_p], {"./theme"},
                   model, args.max_attempts, "v2_shared")
    shared = shared_p.read_text()

    # 3. 逐段
    prev = ""
    for i in range(len(plan_norm["segments"])):
        rel = f"src/Segment_{i + 1}.tsx"
        if not (args.resume and (ws / rel).exists()):
            deps = [theme_p, shared_p] + ([ws / f"src/Segment_{i}.tsx"] if i else [])
            local = {"./theme", "./Shared"} | ({f"./Segment_{i}"} if i else set())
            write_code(ws, rel, build_segment_messages(plan_raw, plan_norm, i, theme, shared, prev), deps, local,
                       model, args.max_attempts, "v2_segment")
        prev = (ws / rel).read_text()

    # 4. 静帧 + 验收
    verrs = validate(ws, dur, w, h)
    gate = audit(ws) if not verrs else {"verdict": "reject", "reasons": verrs}
    log(f"audit: {gate['verdict']}")
    summary["first_verdict"] = gate["verdict"]

    # 5. 修改
    history = []
    if args.revise_rounds > 0:
        gate, history = step_revise(ws, gate, model, args.revise_rounds, w, h, dur)

    # 6. 成片
    ok = render_full(ws) if gate["verdict"] != "reject" or args.render_rejected else False
    log(f"final render: {'ok' if ok else 'skipped or failed'}")
    summary.update({"final_verdict": gate["verdict"], "revise": history, "rendered": ok,
                    "elapsed_s": round(time.time() - t0, 1), "llm_usage": llm.usage_snapshot(),
                    "gate": gate})
    (ws / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--duration", type=int, default=20)
    ap.add_argument("--assets", help='带图片的题目：JSON 列表 [{"file": "assets/x.png", "width": 1200, "height": 800}]')
    ap.add_argument("--assets-root", default=str(PIPELINE_ROOT.parent / "seed_sources/prompt_pool"), help="题目图片的根目录（file 相对它）")
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--max-attempts", type=int, default=3, help="每个文件 / 规划最多尝试几次")
    ap.add_argument("--revise-rounds", type=int, default=2, help="修改最多几轮；模型回复 [] 时提前结束；0 关闭")
    ap.add_argument("--render-rejected", action="store_true", help="验收为 reject 时也渲染成片（默认不渲染）")
    ap.add_argument("--resume", action="store_true")
    s = run(ap.parse_args())
    print(json.dumps({k: s[k] for k in ("first_verdict", "final_verdict", "rendered", "elapsed_s", "llm_usage")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
