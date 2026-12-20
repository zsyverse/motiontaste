"""Export supervised one-decision samples. Input messages are never loss targets."""

import argparse
import hashlib
import json
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

from .context import image_path, length, resources
from .protocol import VIEW_TOOLS, is_studio, view_args
from .results import decision_verdict, omit_reason
from .task import AGENT_TOOLS


def target_labels(prompt_ids, full_ids, budget=49152):
    """Use on unpadded 1-D token sequences after visual token expansion."""
    prefix, sequence = list(prompt_ids), list(full_ids)
    if len(sequence) > budget:
        raise ValueError("Expanded sample exceeds the training budget")
    if not prefix or len(prefix) >= len(sequence):
        raise ValueError("Missing prompt or target")
    if sequence[: len(prefix)] != prefix:
        # Empty thinking joins the template's final LF to the next LF in one BPE token.
        # Mask that whole whitespace token. Never tolerate a mismatch in content.
        from .context import resources

        tok, _ = resources()
        if (
            sequence[: len(prefix) - 1] != prefix[:-1]
            or tok.decode([int(prefix[-1])]) != "\n"
            or tok.decode([int(sequence[len(prefix) - 1])]) != "\n\n"
        ):
            raise ValueError("Prompt and training sequence do not share a valid prefix")
    return [-100] * len(prefix) + sequence[len(prefix) :]


def target_message(reply, normalized=None):
    calls = []
    for i, call in enumerate(reply["tool_calls"]):
        fn = call["function"]
        args = normalized[i]["arguments"] if normalized is not None else fn["arguments"]
        calls.append(
            {
                "id": call.get("id", f"target_{i}"),
                "name": fn["name"],
                "arguments": json.loads(args) if isinstance(args, str) else args,
            }
        )
    return {
        "role": "assistant",
        "content": reply.get("content") or "",
        "reasoning_content": reply.get("reasoning_content") or "",
        "tool_calls": calls,
    }


def decisions(d, summary):
    trace = d / "trace"
    if summary["settings"].get("context_budget") or summary["settings"].get("decision_snapshots"):
        for i in range(1, summary["steps"] + 1):
            yield json.loads((trace / "decisions" / f"{i:04d}.json").read_text())
        return
    # Original harness format. Reconstruct only clean runs with one call per step.
    from .run import first_user, recent_history, snapshot

    turns = json.loads((trace / "turns.json").read_text())
    calls = [json.loads(x) for x in (trace / "calls.jsonl").read_text().splitlines()]
    user = first_user(json.loads((d / "task.json").read_text()))
    settings = summary["settings"]
    if len(turns) != len(calls) or len(turns) != summary["steps"]:
        raise ValueError("Ambiguous legacy calls. Cannot reconstruct inputs.")
    for i, c in enumerate(calls):
        if c["step"] != i + 1 or "format_error" in c:
            raise ValueError("Cannot reconstruct retried legacy calls.")
        h, u = recent_history(turns[:i], user, settings.get("history_steps", 0))
        yield {
            "step": i + 1,
            "messages": snapshot(h, u, settings["max_images"]),
            "target": target_message(c["reply"]),
            "kept_steps": len(h),
        }


def qwen_pair(row, tools, thinking):
    """Serialize a training prefix and supervised suffix with explicit thinking mode."""
    _, template = resources()
    messages, target = deepcopy((row["messages"], row["target"]))
    if thinking and not str(target.get("reasoning_content") or "").strip():
        raise ValueError("Target has no recorded reasoning. Cannot export as a thinking example.")
    for message in messages:
        message.pop("reasoning_content", None)
    if not thinking:
        target.pop("reasoning_content", None)
    options = {
        "tools": [{"type": "function", "function": t} for t in tools],
        "enable_thinking": thinking,
    }
    prompt = template.render(messages=messages, add_generation_prompt=True, **options)
    full = template.render(messages=messages + [target], add_generation_prompt=False, **options)
    suffix = "<think>\n" if thinking else "<think>\n\n</think>\n\n"
    if not prompt.endswith(suffix) or not full.startswith(prompt) or not full.endswith("<|im_end|>\n"):
        raise ValueError("Inconsistent generation prefix or incomplete training target.")
    images = [
        p["file"]
        for m in messages
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if p["type"] == "image"
    ]
    if full.count("<|image_pad|>") != len(images):
        raise ValueError("Image references and prompt markers disagree.")
    return {
        "prompt": prompt,
        "answer": full[len(prompt) :],
        "images": images,
        "kind": "+".join(c["name"] for c in target["tool_calls"]),
        "thinking": thinking,
    }


@contextmanager
def _output_file(path):
    tmp = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False)
    try:
        with tmp:
            yield tmp
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def check_view(trace, op, messages):
    """A supervised inspection must reach the very next decision, with the observed bytes intact."""
    if len(messages) < 2 or messages[-1]["role"] != "tool" or messages[-2]["role"] != "assistant":
        raise ValueError("Missing view in next input")
    last = messages[-1]
    calls = messages[-2].get("tool_calls", [])
    if (
        len(calls) != 1
        or calls[0]["name"] != "view"
        or calls[0]["arguments"] != op["args"]
        or calls[0]["id"] != last["tool_call_id"]
    ):
        raise ValueError("View call differs from next input")
    content = last["content"]
    if "frame" in op["args"]:
        snap = op["images"][0]["snap"]
        if not isinstance(content, list) or [p["file"] for p in content if p["type"] == "image"] != [
            snap
        ]:
            raise ValueError("Missing viewed frame in next input")
        if not any(p.get("text") == op["result"] for p in content):
            raise ValueError("Viewed frame label differs from next input")
        data = image_path(trace, snap).read_bytes()
    else:
        if not isinstance(content, str) or not (
            content == op["result"] or content.startswith(op["result"] + "\n[harness]")
        ):
            raise ValueError("Viewed source differs from next input")
        data = op["result"].removeprefix("Viewed source ").encode()
    if hashlib.sha256(data).hexdigest() != op["view"]["sha256"]:
        raise ValueError("View observation digest mismatch")


def checked_decisions(d, summary, tools):
    """Match feedback to the action that actually produced it before selecting targets."""
    turns = json.loads((d / "trace/turns.json").read_text())
    if not turns or len(turns) != summary["steps"]:
        raise ValueError("Missing execution records for accepted trajectory")
    allowed = {tool["name"] for tool in tools}
    if "view" in allowed and allowed != VIEW_TOOLS:
        raise ValueError("Unrecognized tool profile for view")
    pending_view = state_hash = None
    for step, (row, turn) in enumerate(zip(decisions(d, summary), turns, strict=True), 1):
        ops, target = turn["ops"], row["target"]
        calls = [(c["name"], c["arguments"]) for c in target["tool_calls"]]
        if not calls or row["step"] != step or calls != [(op["tool"], op["args"]) for op in ops]:
            raise ValueError(f"Execution differs from stored target at step {step}")
        if any(name not in allowed for name, _ in calls):
            raise ValueError(f"Unknown tool at step {step}")
        if "reasoning_content" in turn and (turn["reasoning_content"] or "") != (
            target.get("reasoning_content") or ""
        ):
            raise ValueError(f"Recorded reasoning differs at step {step}")
        if is_studio(allowed):
            finish = any(name == "finish" for name, _ in calls)
            if finish and len(calls) != 1:
                raise ValueError("Submission must run alone")
            if step == len(turns) and (not finish or ops[0].get("result")):
                raise ValueError("No successful submission at the end of the trajectory")
        if allowed == VIEW_TOOLS:
            if pending_view is not None:
                check_view(d / "trace", pending_view, row["messages"])
                pending_view = None
            for op in ops:
                if op["tool"] in ("write", "edit") and op.get("result", "").startswith("Saved "):
                    state_hash = op["state_hash"]
                if op["tool"] == "view":
                    view_args(op["args"])
                    if len(ops) != 1:
                        raise ValueError("View must run alone")
                    if decision_verdict(ops) == "view":
                        if not op.get("state_hash") or (state_hash and state_hash != op["state_hash"]):
                            raise ValueError("View workspace version mismatch")
                        pending_view = op
        reason = omit_reason(ops)
        if allowed == VIEW_TOOLS and reason is None:
            row["action_verdict"] = decision_verdict(ops)
        yield row, reason


def export(d, budget, summary=None, output=None, *, pairs=False, thinking="source"):
    trace = d / "trace"
    summary = summary or json.loads((d / "run_summary.json").read_text())
    if (
        not summary["accepted"]
        or summary["exclusions"]
        or summary.get("final_verdict", "accept") != "accept"
        or summary.get("stop", "finished") != "finished"
    ):
        raise ValueError("Only accepted, clean trajectories are eligible.")
    if thinking not in ("source", "on", "off") or (not pairs and thinking != "source"):
        raise ValueError("Specify a thinking override only for Qwen pairs.")
    output = output or trace / ("qwen_" + thinking + ".jsonl" if pairs else "steps.jsonl")
    if output.parent.resolve() != trace.resolve():
        raise ValueError("Keep JSONL beside snaps/ to preserve relative media paths.")
    skipped, saved, peak, with_reasoning = [], 0, 0, 0
    source_thinking = summary["settings"].get("thinking", True)
    enabled = source_thinking if thinking == "source" else thinking == "on"
    snapshot = summary["settings"].get("context_budget") or summary["settings"].get(
        "decision_snapshots"
    )
    meta = trace / "agent.json"
    tools = json.loads(meta.read_text())["tools"] if meta.exists() else AGENT_TOOLS
    # Keep useful repair context, but never teach an action the workspace declined to apply.
    omitted = []
    with _output_file(output) as out:
        for row, reason in checked_decisions(d, summary, tools):
            if reason:
                omitted.append({"step": row["step"], "reason": reason})
                continue
            if pairs:
                for msg in row["messages"]:
                    msg.pop("reasoning_content", None)
                if not enabled:
                    row["target"].pop("reasoning_content", None)
                elif (
                    thinking == "source" and not (row["target"].get("reasoning_content") or "").strip()
                ):
                    omitted.append({"step": row["step"], "reason": "missing_reasoning"})
                    continue
            n = length(
                row["messages"] + [row["target"]],
                trace,
                generation=False,
                thinking=enabled,
                tools=tools,
            )
            if n > budget:
                skipped.append({"step": row["step"], "tokens": n})
                continue
            # The target is separate, so the training collator can mask the entire prompt.
            with_reasoning += int(bool(str(row["target"].get("reasoning_content") or "").strip()))
            if pairs:
                pair = {"step": row["step"], "n": n, **qwen_pair(row, tools, enabled)}
                if "action_verdict" in row:
                    pair["action_verdict"] = row["action_verdict"]
                row = pair
            else:
                row.update(tools=tools, qwen_total_estimate=n, loss_on="target", thinking=enabled)
            row.update(
                task=d.name,
                batch=d.parent.name,
                type="agent_step",
                verdict="accept",
                teacher=summary["model"],
                source="snapshot" if snapshot else "legacy_replay",
            )
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            peak = max(peak, n)
            saved += 1
    stats = dict(
        saved=saved,
        over_budget=skipped,
        omitted=omitted,
        peak_saved=peak,
        budget=budget,
        source_thinking=source_thinking,
        thinking=enabled,
        targets_with_reasoning=with_reasoning,
    )
    with _output_file(output.with_suffix(".stats.json")) as handle:
        json.dump(stats, handle, indent=2)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--budget", type=int, default=49152)
    parser.add_argument(
        "--qwen-pairs",
        action="store_true",
        help="Export tokenizable Qwen prompt/answer pairs with relative images",
    )
    parser.add_argument("--thinking", choices=("source", "on", "off"), default="source")
    args = parser.parse_args()
    if args.budget < 4096:
        parser.error("budget must be at least 4096")
    prefix = f"qwen_{args.thinking}" if args.qwen_pairs else "steps"
    print(
        export(
            args.project,
            args.budget,
            output=args.project / "trace" / f"{prefix}_{args.budget}.jsonl",
            pairs=args.qwen_pairs,
            thinking=args.thinking,
        )
    )
