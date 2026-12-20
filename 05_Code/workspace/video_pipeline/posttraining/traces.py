"""Join API receipts, executed calls, source states and the retained Qwen rows."""

from PIL import Image

from harness import context, feedback, protocol
from harness.changes import prepare_changes
from harness.export_steps import target_message
from harness.results import FEEDBACK, decision_verdict, diagnostic

from .files import SHORT, read, records, require, workspace
from .packing import verify_row
from .policy import assign
from .readability import final_text, plan_change


def replay(files, op, *, check_hash=True):
    """Replay a committed batch transactionally. Never execute generated code."""
    if not op.get("result", "").startswith("Saved "):
        return False
    pending = prepare_changes(op["tool"], op["args"], files.get).pending
    require(pending or not check_hash, "No-op marked as saved")
    if check_hash:
        require(feedback.digest(files | pending) == op.get("state_hash"), "State digest mismatch")
    files.update(pending)
    return True


def successful_calls(trace, summary, turns):
    calls = list(records(trace / "calls.jsonl"))
    require(
        len(calls) == summary["model_calls"] and len(turns) == summary["steps"],
        "Different call or step counts in summary",
    )
    for k in ("prompt_tokens", "completion_tokens"):
        require(sum(r.get(k, 0) for r in calls) == summary["llm_usage"][k], f"Usage drift: {k}")
    executed = []
    for no, record in enumerate(calls, 1):
        require(record["call"] == no and record["step"] == len(executed) + 1, f"Out of order call {no}")
        if not record.get("error_kind"):
            executed.append(record)
    require(
        len(executed) == len(turns) and len(calls) - len(executed) == summary["format_errors"],
        "Format retries mismatch",
    )
    return executed


def as_text(content):
    if isinstance(content, str):
        return content
    return " ".join(item["text"] for item in content if item["type"] == "text")


def check_decision(decision, receipt, task, tools, prior, turn, previous):
    required = {tool["name"]: tool["parameters"]["required"] for tool in tools}
    calls, _ = protocol.decode(
        receipt["reply"],
        required,
        finish_reason=receipt["finish_reason"],
        tokens=receipt["completion_tokens"],
        limit=receipt["reply_limit"],
    )
    target = decision["target"]
    require(target_message(receipt["reply"], calls) == target, "Receipt differs from decision")
    for field in ("step", "kept_steps", "qwen_prompt_estimate", "reply_limit"):
        require(decision[field] == receipt[field], f"{field} differs between receipt and snapshot")
    require(
        [(o["tool"], o["args"]) for o in turn["ops"]]
        == [(c["name"], c["arguments"]) for c in target["tool_calls"]],
        "Action differs from target",
    )
    require(
        (turn.get("reasoning_content") or "") == (target.get("reasoning_content") or ""),
        "Thought differs from recorded decision",
    )
    messages = decision["messages"]
    require(
        [m["role"] for m in messages[:2]] == ["system", "user"]
        and task["prompt"] in as_text(messages[1]["content"]),
        "Task brief mismatch",
    )
    past = [m for m in messages if m["role"] == "assistant"]
    count = decision["kept_steps"]
    require(0 <= count == len(past) <= len(prior), "Invalid history length")
    for msg, step in zip(past, prior[len(prior) - count :], strict=True):
        require(
            [(c["name"], c["arguments"]) for c in msg["tool_calls"]]
            == [(op["tool"], op["args"]) for op in step["ops"]],
            "History differs from earlier actions",
        )
    # A follow-up can be a repair example only if the model actually saw the diagnostic.
    if previous in FEEDBACK:
        return any(
            FEEDBACK[previous] in as_text(m["content"])
            for m in reversed(messages)
            if m["role"] == "tool" and m["tool_call_id"].startswith(f"c{count - 1}_")
        )
    return False


def inspect_step(trace, ops, files, checks):
    previews, paths = [], []
    for op in ops:
        if replay(files, op):
            checks["matched_state"] += 1
        paths.extend(a["path"] for a in op["args"].get("items", []))
        for item in op.get("images", []):
            with Image.open(context.image_path(trace, item["snap"])) as image:
                image.verify()
            checks["frames"] += 1
            previews.append(item["snap"])
    return list(dict.fromkeys(paths)), previews


def audit_task(task, pack, media, holdout, shared, shared_assets, checks):
    tid = task["task_id"]
    root = workspace(SHORT / "videos", tid)
    trace = root / "trace"
    s = read(root / "run_summary.json")
    cfg = s["settings"]
    require(s["prompt"] == task["prompt"] and s["model"] == "deepseek-flash", "Wrong task or teacher")
    require(
        cfg["thinking"] and cfg["reasoning_effort"] == "low" and cfg["reasoning_style"] == "short",
        "Unexpected thinking policy",
    )
    partition = pack.partition(tid)
    passed = s["accepted"] and s["final_verdict"] == "accept" and s["stop"] == "finished"
    require(passed == (partition != "excluded") == ((tid, 0) not in pack.skipped), "Wrong inclusion")
    require(s["rendered"] == (media["state"] == "decoded"), "Missing video evidence")
    tools = read(trace / "agent.json")["tools"]
    require([tool["name"] for tool in tools] == cfg["tools"], "Tool schema mismatch")
    turns = read(trace / "turns.json") if (trace / "turns.json").is_file() else []
    receipts = successful_calls(trace, s, turns)
    checks["calls"] += s["model_calls"]
    tokenizer, _ = context.resources()
    shared_labels = sorted(set(task["meta"]["source_ids"]) & shared)
    files = {}
    steps = []
    previous = None
    for n, (turn, receipt) in enumerate(zip(turns, receipts, strict=True), 1):
        ops = turn["ops"]
        result = decision_verdict(ops)
        decision = read(trace / f"decisions/{n:04d}.json")
        visible = check_decision(decision, receipt, task, tools, turns[: n - 1], turn, previous)
        checks["snapshots"] += 1
        old_plan = files.get("video_plan.json")
        paths, previews = inspect_step(trace, ops, files, checks)
        key = (tid, n)
        line, row = pack.rows.get(key, (0, None))
        skip = pack.skipped.get(key, "")
        if partition != "excluded":
            require(bool(row) != bool(skip), f"Missing or duplicated disposition {key}")
        if row:
            labels = verify_row(row, decision, tools, trace, tokenizer)
            size = row["reasoning_tokens"]
            checks["rows"] += 1
        else:
            labels = 0
            text = decision["target"].get("reasoning_content") or ""
            size = len(tokenizer.encode(text, add_special_tokens=False).ids)
        group = assign(
            partition, skip, bool(shared_labels), result, size, shared_asset=tid in shared_assets
        )
        kind = "+".join(op["tool"] for op in ops)
        steps.append(
            dict(
                task=tid,
                step=n,
                line=line,
                source_split=partition,
                kind=kind,
                stage=row["stage"] if row else "unpacked",
                verdict=result,
                previous=previous,
                policy=group,
                original_skip=skip,
                thought=size,
                cot_labels=labels,
                target_tokens=row["target_tokens"] if row else 0,
                length=row["n"] if row else 0,
                history=decision["kept_steps"],
                call=receipt["call"],
                feedback_visible=visible,
                paths=paths,
                reason=" / ".join(filter(None, (diagnostic(op) for op in ops))),
                previews=previews,
                plan_change=plan_change(old_plan, files.get("video_plan.json")),
            )
        )
        previous = result
    require(feedback.fingerprint(root) == feedback.digest(files), "Final source digest mismatch")
    require((previous == "finish") == s["rendered"], "Submission does not match the final movie")
    checks["workspaces"] += 1
    return dict(
        task=tid,
        split=partition,
        holdout=tid in holdout,
        shared=shared_labels,
        shared_asset=tid in shared_assets,
        prompt=task["prompt"],
        status=s["final_verdict"],
        stop=s["stop"],
        media=s.get("artifact"),
        readability=final_text(root, s["final_verdict"]) if s["rendered"] else None,
        canvas=s["canvas"],
        duration=s["duration_s"],
        issues=media.get("issues", []),
        steps=steps,
        format_errors=s["format_errors"],
        mode=task["mode"],
        calls=s["model_calls"],
    ), cfg
