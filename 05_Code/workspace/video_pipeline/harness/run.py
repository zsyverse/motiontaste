"""智能体执行框架：一个模型用 6 个工具（write_file / edit_file / read_file / run / view_images / finish）做完一条视频。

  python3 -m harness.run --prompt "..." --project-dir project_x --width 1920 --height 1080 --duration 20 --model qwen3.5-9b
  python3 -m harness.run --tasks tasks.jsonl --batch-dir batch_x --model qwen3.5-9b [--parallel 2]
      tasks.jsonl 每行：{"task_id", "prompt", "canvas": {"width", "height", "fps", "durationInFrames"}}
      带图片的题目（I2V）多一项 "assets": [{"file": "assets/x.png", "width", "height"}]（单条时用 --assets 给同样的 JSON）；
      图片从 --assets-root 拷进工作区 public/，并附在第一条用户消息后面发给模型。

和分阶段流水线 run_v2.py 是并列的两种推理方式：run_v2 每一步是一次独立调用，这里是一段带工具的连续对话。
模型通过 OpenAI 兼容接口的工具调用接入（--base-url，可用逗号给多个地址轮流用；密钥读环境变量 HARNESS_API_KEY）。
Qwen3.5 在 vLLM 上用 --enable-auto-tool-choice --tool-call-parser qwen3_coder。
发给模型的消息与训练样本同格式：系统提示、用户消息、tools 见 harness/task.py。

  --context-budget 49152  输入与输出合计的估算上限。0 关闭结构化记忆和自动导出
  --history-steps 4     保留最近最多 4 步，超出预算时优先丢弃旧步骤
  --max-steps 60        模型最多回复多少次；剩 10 次和最后 4 次时在工具结果里提醒收尾
  --max-images 4        一次请求里最多带几张图（较早的图在请求里省略，轨迹里全部保留）；一次 view_images 也不能超过这个数
  --one-observation     一次回复最多一个 run / view_images 且放在最后，违反的回复整条不执行
  --no-thinking         关闭 Qwen 或 DeepSeek 的思考模式

提交（finish）不直接信任：框架只拿交付的文件在干净目录里从头编译、检查、验收、渲染，全部通过才接受，
成片以这次重渲染的为准；没通过就把原因作为 finish 的结果发回，模型可以接着改（做法来自 Video-Coder 的执行框架）。
run_summary.json 的 exclusions 记录这条轨迹不能当训练数据的原因（从未渲染成功、超出预算、含无效工具调用等）。

产物（<项目目录>/）：video_plan.json、src/*.tsx、out/final.mp4、out/quality_gate.json、run_summary.json、
  trace/agent.json（完整轨迹，训练样本格式）、trace/calls.jsonl（每次模型调用）、trace/snaps/（模型看过的图）。
中断后用同样的命令重跑，会从 trace/turns.json 记录的那一步接着做；已经有 run_summary.json 的不重跑。
"""

import json
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from pipeline.contract import install_media

from . import client, context, feedback, protocol
from .checkpoint import PendingStep, append_call, read_calls
from .checkpoint import save as _save
from .client import ModelError
from .jobs import prepare_jobs
from .messages import recent_history, wire
from .task import AGENT_SYSTEM, AGENT_TOOLS, ROOT, user_message
from .tools import Workspace

REQUIRED = {t["name"]: t["parameters"]["required"] for t in AGENT_TOOLS}


def setup(
    d: Path,
    prompt: str,
    width: int,
    height: int,
    duration_s: int,
    media: list[dict] | None = None,
    assets_root: str = "",
) -> None:
    for m in media or []:
        path = Path(m["sandbox_path"])
        if not m["sandbox_path"] or path.is_absolute() or ".." in path.parts:
            raise ValueError("Asset paths must be relative to the assets directory.")
    for sub in ("src", "public", "out", "trace"):
        if (d / sub).is_symlink():
            raise ValueError(f"Workspace directory {sub} cannot be a symlink.")
        (d / sub).mkdir(parents=True, exist_ok=True)
    for f in ("index.ts", "style.css"):
        (d / "src" / f).write_text((ROOT / "renderer/template" / f).read_text())
    (d / "package.json").write_text('{"name":"harness-project","private":true,"type":"module"}')
    media = media or []
    install_media(d, media, Path(assets_root))
    for (
        m
    ) in media:  # 模型看到的题目图片也存进 trace/snaps，轨迹里按这个路径引用（和造数据的转换脚本同名）
        (d / "trace/snaps").mkdir(exist_ok=True)
        shutil.copy(d / "public" / m["sandbox_path"], d / "trace" / _asset_snap(m))
    (d / "contract.json").write_text(
        json.dumps(
            {
                "duration_s": duration_s,
                "width": width,
                "height": height,
                **({"assets": media} if media else {}),
            }
        )
    )
    (d / "task.json").write_text(
        json.dumps(
            {
                "prompt": prompt,
                "width": width,
                "height": height,
                "duration_s": duration_s,
                **({"media": media} if media else {}),
            },
            ensure_ascii=False,
            indent=1,
        )
    )


def _asset_snap(m: dict) -> str:
    return "snaps/asset__" + m["sandbox_path"].replace("/", "__")


def first_user(task: dict):
    """第一条用户消息：纯文字题目是一段文字；带图片的题目是 [文字, 图片…]。"""
    media = task.get("media") or []
    text = user_message(task["prompt"], task["width"], task["height"], task["duration_s"], media)
    return (
        [{"type": "text", "text": text}] + [{"type": "image", "file": _asset_snap(m)} for m in media]
        if media
        else text
    )


def to_messages(turns: list[dict], user) -> list[dict]:
    """轨迹的存储格式：assistant 带 reasoning_content 和 tool_calls（arguments 是对象），tool 消息是文本或图片列表。"""
    msgs = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": user}]
    for n, t in enumerate(turns):
        tcs = [
            {"id": f"c{n}_{i}", "name": o["tool"], "arguments": o["args"]}
            for i, o in enumerate(t["ops"])
        ]
        msgs.append(
            {
                "role": "assistant",
                "content": t.get("content", ""),
                "reasoning_content": t.get("reasoning_content", t["text"]),
                "tool_calls": tcs,
            }
        )
        for tc, o in zip(tcs, t["ops"], strict=True):
            if o.get("images"):
                msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": ([{"type": "text", "text": o["result"]}] if o.get("result") else [])
                        + [{"type": "image", "file": i["snap"]} for i in o["images"]],
                    }
                )
            elif "result" in o:
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": o["result"]})
    return msgs


def snapshot(turns, user, max_images):
    """Store the exact input with local image references, before API serialization."""
    msgs = to_messages(turns, user)
    if isinstance(user, list):
        max_images -= sum(p["type"] == "image" for p in user)
        if max_images < 0:
            raise ValueError("The task has more reference images than --max-images.")
    for m in reversed(msgs):
        if m["role"] == "tool" and isinstance(m["content"], list):
            count = sum(p["type"] == "image" for p in m["content"])
            if not max_images:
                m["content"] = (
                    "".join(p["text"] + "\n" for p in m["content"] if p["type"] == "text")
                    + f"{count} frame(s) shown earlier, omitted here"
                )
            elif count > max_images:
                images = [p for p in m["content"] if p["type"] == "image"]
                selected = context.frame_indices(count, max_images)
                label = ", ".join(str(i + 1) for i in selected)
                m["content"] = (
                    [{"type": "text", "text": f"Showing frames {label} of {count} in order."}]
                    + [p for p in m["content"] if p["type"] == "text"]
                    + [images[i] for i in selected]
                )
                max_images = 0
            else:
                max_images -= count
                m["content"] = [{"type": "text", "text": f"{count} frame(s):"}] + m["content"]
    return msgs


def to_request(turns, user, trace, max_images):
    return wire(snapshot(turns, user, max_images), trace)


def ask(messages, args, reply_limit=None):
    """Keep the historical injection point for test clients and budget meters."""
    return client.ask(messages, args, reply_limit, http=requests, tools=AGENT_TOOLS, required=REQUIRED)


def retry_note(record, turns, d, count):
    note = "[harness] Last reply was not executed. " + record.get("format_error", "")[:400]
    if context.studio_mode():
        if record.get("error_kind") == "unknown_tool":
            last = next(
                (op.get("result", "") for t in reversed(turns) for op in reversed(t["ops"])), ""
            )
            note += "\n" + feedback.source_hint(d, last, record.get("repair_path"), budget=1050)
        if count >= 2:
            note += "\nLast retry. Return one compact call. Use write for a complete missing or corrected file, edit for one known change, or finish if ready."
    return note


SHORT_REASONING = "\nKeep reasoning concise and action-oriented. Focus only on essential design decisions, implementation constraints and concrete errors. Avoid repeated analysis, code rehearsal and redundant verification. Preserve full code quality and completeness. Use these soft limits for reasoning only, never for tool arguments or code: 4096 tokens for a plan, 1024 for shared helpers, 4096 for segment implementation, 768 for a repair, 128 for finish. For a combined step use the largest applicable limit. Act as soon as ready."


def reasoning_style(args, studio, previous):
    style = getattr(args, "reasoning_style", "auto")
    if style != "auto":
        return style
    if previous is not None:
        return previous.get("reasoning_style", "original")
    if (
        studio
        and args.model.lower().startswith("deepseek")
        and not args.no_thinking
        and args.reasoning_effort == "low"
    ):
        return "short"
    return "original"


def run_one(d: Path, args) -> dict:
    task = json.loads((d / "task.json").read_text())
    user = first_user(task)
    studio = context.studio_mode()
    slots = args.max_images - len(task.get("media") or []) if studio else args.max_images
    ws, trace = Workspace(d, slots), d / "trace"
    config = trace / "context.json"
    sampling = {
        "temperature": args.temperature,
        "repetition_penalty": getattr(args, "repetition_penalty", None),
        "seed": getattr(args, "seed", None),
        "tools": list(REQUIRED),
        "one_observation": args.one_observation,
    }
    previous = json.loads(config.read_text()) if config.exists() else None
    style = reasoning_style(args, studio, previous)
    sampling["reasoning_style"] = style
    system = AGENT_SYSTEM + (SHORT_REASONING if style == "short" else "")

    def decision_snapshot(turns, user, max_images):
        messages = snapshot(turns, user, max_images)
        messages[0]["content"] = system
        return messages

    policy = {
        "budget": args.context_budget,
        "history": args.history_steps,
        "max_images": args.max_images,
        "effort": args.reasoning_effort,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "max_steps": args.max_steps,
        "thinking": not args.no_thinking,
        **sampling,
    }
    if args.context_budget and (trace / "turns.json").exists() and not config.exists():
        raise ValueError("Legacy run. Resume with --context-budget 0 and original history settings.")
    if previous is not None:
        old = {"reasoning_style": "original", **previous}
        if any(policy.get(k) != v for k, v in old.items()):
            raise ValueError(f"{d}: resume with original settings in {config}")
    turns, stop, note, bad = [], "step_limit", "", 0
    past = read_calls(trace / "calls.jsonl")
    if (trace / "turns.json").exists():  # 接着上次中断的地方做
        turns = json.loads((trace / "turns.json").read_text())
        if any(o["tool"] not in REQUIRED for t in turns for o in t["ops"]):
            raise ValueError("The workspace belongs to a different tool profile.")
        print(f"  {d.name}: resuming after step {len(turns)}", flush=True)
    _save(config, policy)
    resume_step = None
    if studio:
        ws.journal = PendingStep(d)
        resume_step = ws.journal.recover(len(turns), past)
        ws.last_check = next(
            (
                feedback.outcome(o["result"])
                for t in reversed(turns)
                for o in reversed(t["ops"])
                if o.get("result", "").startswith("Saved ")
            ),
            "",
        )
    if getattr(args, "retry_model_errors", False) and (d / "run_summary.json").is_file():
        # Keep the interrupted result. Only archive it once the original settings and
        # workspace have been checked and the continuation can actually start.
        (d / "run_summary.json").replace(trace / f"interrupted-{time.time_ns()}.json")
    progress = feedback.Progress()
    legacy_invalid = False
    for t in context.safe_turns(turns):
        legacy_invalid |= not bool(t["ops"])
        for op in t["ops"]:
            progress.observe(op)
    for row in reversed(past):
        if "format_error" not in row or row["step"] != len(turns) + 1:
            break
        bad += 1
    if bad:
        note = retry_note(past[-1], turns, d, bad)
    if (
        turns
        and turns[-1]["ops"]
        and turns[-1]["ops"][-1]["tool"] == "finish"
        and "result" not in turns[-1]["ops"][-1]
    ):
        v = ws.verify()
        stop = "finished" if v["rendered"] else "verification_failed"
    elif bad >= 3:
        stop = "bad_format"
    elif progress.stuck:
        stop = "repeated_failure"
    start = time.time() - (past[-1]["t"] if past else 0)
    n_calls = len(past)
    errors = Counter(p.get("error_kind", "format") for p in past if "format_error" in p)
    normalizations = Counter(k for p in past for k in p.get("normalizations", []))
    usage = {k: sum(p[k] for p in past) for k in ("prompt_tokens", "completion_tokens")}
    max_prompt = max([p["prompt_tokens"] for p in past], default=0)
    while stop == "step_limit" and len(turns) < args.max_steps:
        if resume_step:
            inputs, stats = resume_step["inputs"], resume_step["stats"]
        elif args.context_budget:
            try:
                inputs, stats = context.select(turns, user, trace, args, decision_snapshot, note)
            except OverflowError:
                stop = "context_limit"
                break
        else:
            if studio:
                safe = context.safe_turns(turns)
                history = context.request_history(
                    [t for t in safe if t["ops"]][-args.history_steps :], args
                )
                state = context.studio_state(safe, trace, args.max_steps - len(turns), note)
                request_user = context.add_memory(user, state, len(history))
            else:
                history, request_user = recent_history(turns, user, args.history_steps)
            inputs = decision_snapshot(history, request_user, args.max_images)
            context.retry_reminder(inputs, note)
            if note and not studio:
                inputs.append({"role": "user", "content": note})
            stats = {"kept_steps": len(history), "reply_limit": args.max_tokens}
        err = None
        if resume_step:
            rec = past[-1]
            calls, _ = protocol.decode(
                rec["reply"],
                REQUIRED,
                finish_reason=rec.get("finish_reason"),
                tokens=rec["completion_tokens"],
                limit=stats["reply_limit"],
            )
            text = rec["reply"].get("reasoning_content") or rec["reply"].get("content") or ""
        else:
            msgs = wire(inputs, trace)
            for attempt in range(3):
                try:
                    text, calls, rec = ask(msgs, args, stats["reply_limit"])
                    err = None
                    break
                except ModelError as e:
                    err = e
                    if e.kind != "api" or re.match(r"HTTP 4(?!08|29)", str(e)) or attempt == 2:
                        break
                    time.sleep(5 * (attempt + 1))
        rec = err.record if err else rec
        if rec and not resume_step:
            n_calls += 1
            usage = {k: usage[k] + rec[k] for k in usage}
            max_prompt = max(max_prompt, rec["prompt_tokens"])
            if err:
                rec["format_error"] = str(err)
            normalizations.update(rec.get("normalizations", []))
            record = {
                "call": n_calls,
                "step": len(turns) + 1,
                "t": round(time.time() - start),
                **rec,
                **stats,
            }
            if studio and not err:
                ws.journal.begin(len(turns) + 1, n_calls, inputs, stats, record)
            append_call(trace, record)
        if err and err.kind == "format":  # 不记进轨迹，带着说明重问，最多连续 3 次
            bad += 1
            errors[rec.get("error_kind", "format")] += 1
            # Strict collection excludes any malformed receipt. Do not pay for a doomed retry.
            if bad >= 3 or getattr(args, "stop_on_format_error", False):
                stop = "bad_format"
                break
            note = retry_note(rec, turns, d, bad)
            continue
        if err:
            stop = "context_limit" if err.kind == "context_limit" else f"model_error: {str(err)[:200]}"
            break
        bad, note, ops, done = 0, "", [], False
        resume_step = None
        for c in calls:
            res = ws.execute(c["name"], c["arguments"])
            op = {"tool": c["name"], "args": c["arguments"], **res}
            issue = progress.observe(op)
            if issue:
                op["loop"] = issue
                op["result"] += (
                    "\n[harness] The same error persists. Fix the exact failing line in the supplied source "
                    "or simplify and rewrite that file. Avoid unrelated numerical tweaks."
                    if issue == "unchanged_error"
                    else "\n[harness] No progress. Stop switching between the same versions. "
                    "Simplify the failing code. If the current preview passes and matches the request, call finish."
                )
            ops.append(op)
            done = c["name"] == "finish" and not res
        left = args.max_steps - len(turns) - 1
        told = next((o for o in ops if "result" in o), None)
        if told and told["tool"] != "view" and (left == 10 or 0 < left <= 4):
            if "write" in REQUIRED:
                told["result"] += (
                    f"\n[harness] {left} replies left. Fix remaining issues and call finish."
                )
            else:
                told["result"] += (
                    f"\n[harness] {left} replies left. Leave the files in a working state: ./validate.sh, ./audit.sh, ./check.sh full, then finish."
                )
        if args.context_budget or studio:
            from .export_steps import target_message

            target = target_message(rec["reply"], calls)
            row = {"step": len(turns) + 1, "messages": inputs, "target": target, **stats}
            steps = trace / "decisions"
            steps.mkdir(exist_ok=True)
            _save(steps / f"{len(turns) + 1:04d}.json", row)
        turns.append(
            {
                "text": text,
                "ops": ops,
                "content": rec["reply"].get("content") or "",
                "reasoning_content": rec["reply"].get("reasoning_content") or "",
            }
        )
        _save(trace / "turns.json", turns)
        if studio:
            ws.journal.finish()
        print(
            f"  {d.name} step {len(turns)}: {[o['tool'] for o in ops]} prompt={rec['prompt_tokens']} t={round(time.time() - start)}s",
            flush=True,
        )
        if done:
            stop = "finished"
            break
        if progress.stuck:
            stop = "repeated_failure"
            break
    valid = [t for t in context.safe_turns(turns) if t["ops"]]
    transcript = to_messages(valid, user)
    transcript[0]["content"] = system
    _save(trace / "agent.json", {"tools": AGENT_TOOLS, "messages": transcript})
    flat = [o for t in turns for o in t["ops"]]
    checks = [o for o in flat if o["tool"] != "view"]
    if stop == "finished":
        v = ws.verification
    elif studio:
        v = (
            ws.verification
            if flat and flat[-1]["tool"] == "finish" and hasattr(ws, "verification")
            else ws.unsubmitted()
        )
    else:
        v = ws.verify()
    fmt_errors = sum(errors.values())
    accepted = stop == "finished" and v["accepted"]
    tool_errors = sum(str(o.get("result", "")).startswith("error:") for o in flat)
    # 无效调用只算格式错和越界的调用；edit_file 没匹配上、提交被拒是正常的试错，不算
    invalid = sum(
        bool(
            re.match(
                r"error: (command not allowed|.* is not a file you may write|give 1 to )",
                str(o.get("result", "")),
            )
        )
        for o in flat
    )
    # 轨迹能否当训练数据（Video-Coder 的清洗规则：从未渲染成功、超出回合或上下文预算、含无效工具调用的都丢弃）
    exclusions = [
        name
        for name, hit in (
            ("never_rendered", not v["rendered"]),
            ("not_accepted", not accepted),
            ("needs_review", v["verdict"] == "review"),
            ("unchanged_loop", any(o.get("loop") for o in flat)),
            ("budget_exceeded", stop in ("step_limit", "context_limit")),
            ("run_failed", stop not in ("finished", "step_limit", "context_limit")),
            ("invalid_tool_calls", fmt_errors + invalid > 0 or legacy_invalid),
        )
        if hit
    ]
    summary = {
        "prompt": task["prompt"],
        "model": args.model,
        "pipeline": "harness",
        "canvas": [task["width"], task["height"]],
        "duration_s": task["duration_s"],
        "stop": stop,
        "accepted": accepted,
        "rendered": v["rendered"],
        "submitted": any(o["tool"] == "finish" for o in flat),
        "artifact": v.get("artifact"),
        "verification_scope": "technical",
        "content_verified": False,
        "needs_review": v["verdict"] == "review",
        "last_check": feedback.outcome(checks[-1].get("result", ""))[:700] if checks else note[:400],
        "format_error_kinds": dict(errors),
        "normalizations": dict(normalizations),
        "failed_checks": sum(feedback.failed(o.get("result")) for o in checks),
        "loop_warnings": sum(bool(o.get("loop")) for o in flat),
        "steps_with_reasoning": sum(bool((t.get("reasoning_content") or "").strip()) for t in turns),
        "final_verdict": v["verdict"],
        "verification": v["report"],
        "exclusions": exclusions,
        "elapsed_s": round(time.time() - start, 1),
        "steps": len(turns),
        "model_calls": n_calls,
        "llm_usage": {**usage, "max_prompt_tokens": max_prompt},
        "tool_counts": {t["name"]: sum(o["tool"] == t["name"] for o in flat) for t in AGENT_TOOLS},
        "tool_errors": tool_errors,
        "format_errors": fmt_errors,
        "settings": {
            "max_steps": args.max_steps,
            "history_steps": args.history_steps,
            "context_budget": args.context_budget,
            "max_images": args.max_images,
            "one_observation": args.one_observation,
            "thinking": not args.no_thinking,
            "decision_snapshots": bool(studio or args.context_budget),
            "reasoning_effort": args.reasoning_effort,
            "max_tokens": args.max_tokens,
            **sampling,
        },
    }
    if "view" in REQUIRED:
        summary["view_counts"] = dict(
            Counter(o.get("view", {}).get("origin", "error") for o in flat if o["tool"] == "view")
        )
    _save(d / "run_summary.json", summary)
    if args.context_budget and not exclusions:
        from .export_steps import export

        try:
            summary["sft"] = export(d, args.context_budget, summary)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            # A failed optional data export must not lose a verified movie or
            # cause the launcher to rerun a paid job.
            summary["sft_error"] = str(exc)[:300]
            print(f"  {d.name}: SFT export failed: {summary['sft_error']}", flush=True)
        _save(d / "run_summary.json", summary)
    return summary


def main(argv=None) -> None:
    args, todo = prepare_jobs(argv, setup, studio=context.studio_mode())
    with ThreadPoolExecutor(max(1, args.parallel)) as ex:
        for s in ex.map(lambda d: run_one(d, args), todo):
            print(
                json.dumps(
                    {
                        k: s[k]
                        for k in (
                            "stop",
                            "accepted",
                            "final_verdict",
                            "exclusions",
                            "elapsed_s",
                            "steps",
                            "model_calls",
                            "llm_usage",
                            "tool_counts",
                        )
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
