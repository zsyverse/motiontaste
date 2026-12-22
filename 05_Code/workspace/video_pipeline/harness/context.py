"""Context selection and Qwen3.5-9B length accounting. No access to future turns."""
import json
import math
import os
import re
import sys
from functools import cache
from pathlib import Path
from .task import AGENT_TOOLS, ROOT
from .feedback import excerpt, outcome, source_hint
from .protocol import InvalidCall, decode, is_studio


ACTIVE_TOOLS = AGENT_TOOLS


def frame_indices(count, room):
    """Choose a representative subset without losing all previews to input assets."""
    k = min(count, max(room, 0))
    if k == 1:
        return [count // 2]
    return [round(i * (count - 1) / (k - 1)) for i in range(k)]


def image_path(trace, name):
    """Resolve only snapshots under this trace, including in resumed legacy inputs."""
    if (not isinstance(name, str) or Path(name).parent != Path("snaps")
            or Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".gif"}):
        raise ValueError("Bad image reference")
    file = trace / name
    if file.resolve() != trace.resolve() / name or not file.is_file():
        raise ValueError("Missing or unsafe image reference")
    return file


def memory(turns, remaining):
    files, checks, plan, revision = {}, {}, "", 0
    for n, turn in enumerate(turns, 1):
        ops = []
        for op in turn["ops"]:
            if op["tool"] in ("write","edit") and op.get("result","").startswith("Saved "):
                ops.extend(dict(tool=op["tool"]+"_file",args=x,result="ok") for x in op["args"]["items"])
                ops.append(dict(tool="run",args={"command":"automatic review"},result=op["result"].split("\n",1)[-1]))
            else:
                ops.append(op)
        for op in ops:
            name, a, result = op["tool"], op["args"], str(op.get("result", ""))
            if name in ("write_file", "edit_file") and result.startswith("ok"):
                path = a["path"]
                files[path] = n
                revision += 1
                if path == "video_plan.json":
                    plan = str(a["content"]) if name == "write_file" else plan.replace(str(a["old"]), str(a["new"]), 1)
            elif name in ("run", "finish"):
                cmd = str(a.get("command", "finish")).strip()
                if cmd.startswith("./check.sh ") and not cmd.endswith(" full"):
                    cmd = "preview"
                checks[cmd[:70]] = {"step": n, "revision": revision, "result": result[:420]}
    summary = {}
    if plan:
        try:
            data = json.loads(plan)
            summary["design"] = str(data.get("design_notes", ""))[:380]
            summary["style"] = json.dumps(data.get("design_tokens", {}), ensure_ascii=False)[:320]
            shots = [x for seg in data["segments"] for x in seg["shots"]]
            summary["shot_count"] = len(shots)
            summary["shots"] = [[x.get("duration_s"), str(x.get("narrative_role", ""))[:70],
                                 str(x.get("required_texts", ""))[:100]] for x in shots[:8]]
        except (ValueError, KeyError, TypeError, AttributeError):
            summary["plan_status"] = "Invalid or incomplete. Correct video_plan.json."
    recent = sorted(checks.items(), key=lambda x: x[1]["step"])[-6:]
    for _, check in recent:
        check["recheck_after_edits"] = check.pop("revision") != revision
    last = []
    if turns:
        for op in turns[-1]["ops"][-3:]:
            a = op["args"]
            result = str(op.get("result", "images available via view_images"))
            if op["tool"] == "view":
                result = result.partition("\n")[0]
            last.append([op["tool"], str(a.get("path", a.get("frame", a.get("command",""))))[:100],
                         result[:240]])
    return {"steps_left": remaining, "plan": summary, "last_actions": last,
            "file_last_modified_step": dict(sorted(files.items(), key=lambda x:x[1])[-20:]),
            "latest_checks": dict(recent)}


def add_memory(user, state, kept):
    guide = ("Only write, edit and finish exist. Use the supplied source. Checks run automatically. "
             if "remaining_files" in state else
             "Read current files as needed. Use targeted edits. Recheck stale failures before submitting. ")
    if view_enabled():
        guide = ("Use write, edit, view or finish. Checks and previews are automatic. "
                 "If needed, view one global frame or one current source path. ")
    note = ("\n\n[harness] Workspace persists. " + guide +
            f"Last {kept} complete exchanges follow. Workspace summary:\n"
            + json.dumps(state, ensure_ascii=False))
    return user + note if isinstance(user, str) else user + [{"type":"text","text":note}]


@cache
def resources():
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    folder = Path(os.environ.get("QWEN_BASE") or ROOT / ".cache/qwen9")
    try:
        from tokenizers import Tokenizer
    except ImportError:
        sys.path.append(str(ROOT / ".cache/qwen_deps"))
        from tokenizers import Tokenizer
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value, **kw: json.dumps(value, ensure_ascii=False, **kw)
    template = env.from_string((folder / "chat_template.jinja").read_text())
    return Tokenizer.from_file(str(folder / "tokenizer.json")), template


def length(messages, trace, generation=True, thinking=True, tools=AGENT_TOOLS):
    """Exact templated text tokens plus estimated vision patches at 32px per merged patch."""
    from PIL import Image
    tok, template = resources()
    text = template.render(messages=messages, tools=[{"type":"function","function":t} for t in tools],
                           add_generation_prompt=generation, enable_thinking=thinking)
    count = len(tok.encode(text, add_special_tokens=False).ids)
    for msg in messages:
        if not isinstance(msg.get("content"), list):
            continue
        for part in msg["content"]:
            if part["type"] == "image":
                with Image.open(image_path(trace, part["file"])) as im:
                    w, h = im.size
                count += max(64, math.ceil(w/32)*math.ceil(h/32)) - 1
    return count


def studio_mode():
    return is_studio(t["name"] for t in ACTIVE_TOOLS)


def view_enabled():
    return any(t["name"] == "view" for t in ACTIVE_TOOLS)


def request_history(turns, args):
    # Qwen supervision uses the previous actions and results, with reasoning
    # supervised only on the current decision. Keep full provider records on disk.
    if studio_mode() and getattr(args, "model", "").lower().startswith("qwen"):
        return [dict(t, text="", reasoning_content="") for t in turns]
    return turns


def retry_reminder(messages, note):
    """Put the correction after the latest result without changing tool-call pairing."""
    if not note or not studio_mode() or messages[-1]["role"] != "tool":
        return
    tail = "\n" + note.partition("\n")[0][:380]
    if isinstance(messages[-1]["content"], str):
        messages[-1]["content"] += tail
    else:
        messages[-1]["content"].append({"type": "text", "text": tail})


def safe_turns(turns):
    """An interrupted legacy run may contain a partial string in place of items."""
    if not studio_mode():
        return turns
    required = {t["name"]: t["parameters"]["required"] for t in ACTIVE_TOOLS}
    safe = []
    for turn in turns:
        ops = turn["ops"]
        try:
            calls, _ = decode({"tool_calls": [{"function": {"name": op["tool"], "arguments": op["args"]}}
                                              for op in ops]}, required)
        except InvalidCall:
            safe.append({"text": "", "ops": []})
            continue
        clean = []
        for op, call in zip(ops, calls):
            op = dict(op, args=call["arguments"])
            if "result" in op and op["tool"] != "view":
                text = str(op["result"]).replace("Write in one batch:", "Missing files:")
                text = re.sub(r"(?i)read the file, or ", "", text)
                op["result"] = text[:4400]
            clean.append(op)
        safe.append(dict(turn, ops=clean))
    return safe


def studio_state(turns, trace, remaining, note=""):
    state = memory(turns, remaining)
    workspace = trace.parent
    missing = ["video_plan.json"]
    try:
        plan = json.loads((workspace / "video_plan.json").read_text())
        if isinstance(plan, dict) and isinstance(plan.get("segments"), list) and plan["segments"]:
            files = ["src/Shared.tsx"] + [f"src/Segment_{i+1}.tsx" for i in range(len(plan["segments"]))]
            missing = [p for p in files if not (workspace / p).is_file()]
    except (OSError, ValueError, RecursionError):
        pass
    state["remaining_files"] = missing
    last = next((op.get("result", "") for t in reversed(turns) for op in reversed(t["ops"])
                 if op["tool"] != "view"), "")
    check = outcome(last)
    if check.startswith("FAILED") and "Shared.tsx" in check and missing:
        state["next_action"] = "Fix the errors in src/Shared.tsx in one exact edit batch."
    elif missing == ["video_plan.json"] or (check.startswith("FAILED") and missing):
        state["next_action"] = "Write or correct a compact video_plan.json. Checks are automatic."
    elif missing:
        state["next_action"] = "Write " + missing[0] + " now. Use short, complete files."
        if missing[0] == "src/Shared.tsx" and len(missing) == 2:
            state["next_action"] += " If self-contained, use export {}; and include the short segment in that call."
    elif check.startswith(("verdict: ACCEPT", "verdict: REVIEW")):
        state["next_action"] = "Check the requested subject and timing. If correct, call finish alone now."
    else:
        state["next_action"] = "Fix the first issue with an exact edit or rewrite only the faulty file. Avoid repeating a failed change."
    if note:
        state["retry_instruction"] = note[:1800]
    return state


def select(turns, user, trace, args, build, note=""):
    studio = studio_mode()
    turns = safe_turns(turns)
    remaining = args.max_steps - len(turns)
    state = studio_state(turns, trace, remaining, note) if studio else memory(turns, remaining)
    turns = request_history([t for t in turns if t["ops"]], args)
    # A trailing user turn makes the Qwen template hide earlier reasoning while
    # DeepSeek still bills it. Put retry guidance in the original request instead.
    if note and not studio:
        state["retry_instruction"] = note[:600]
    reserve = min(args.max_tokens, args.context_budget // 2, 16384)
    if studio and getattr(args, "model", "").lower().startswith("qwen") and not args.no_thinking:
        reserve = min(args.max_tokens, args.context_budget * 3 // 4)
    # Drop whole exchanges first. Keep the latest tool results whenever possible.
    # A view without the requested bytes or text is a misleading observation. Never replace
    # the latest view with a condensed status line when compacting a decision.
    keep_view = bool(turns and turns[-1]["ops"][-1]["tool"] == "view")
    minimum = 1 if keep_view else (-1 if studio else 0)
    for k in range(min(args.history_steps, len(turns)), minimum - 1, -1):
        history = turns[-k:] if k > 0 else []
        current = state
        if studio and k == 0 and turns:
            current = dict(state)
            last = str(turns[-1]["ops"][-1].get("result", ""))
            current["latest_feedback"] = last[:1800]
            hint = source_hint(trace.parent, last)
            if not hint and state["remaining_files"] and (trace.parent/"src/Shared.tsx").is_file():
                hint = excerpt(trace.parent, "src/Shared.tsx", budget=2200)
            if hint:
                current["workspace_excerpt"] = hint
        if k < 0:
            current = {key: state[key] for key in ("remaining_files", "steps_left", "next_action")}
            if note:
                current["retry_instruction"] = note[:450]
            if turns:
                current["latest_feedback"] = str(turns[-1]["ops"][-1].get("result", ""))[:450]
        u = add_memory(user, current, len(history))
        msgs = build(history, u, args.max_images)
        retry_reminder(msgs, note)
        size = length(msgs, trace, thinking=not args.no_thinking, tools=ACTIVE_TOOLS)
        room = args.context_budget - size - 512
        if room >= reserve or (not studio and k <= 1 and room >= min(4096, args.max_tokens)) or (k <= max(0, minimum) and room >= 1024):
            return msgs, {"kept_steps":len(history), "qwen_prompt_estimate":size, "reply_limit":min(room,args.max_tokens)}
    raise OverflowError("Task and workspace summary exceed context budget")
