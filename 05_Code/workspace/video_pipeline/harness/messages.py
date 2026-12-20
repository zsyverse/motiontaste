"""History selection and conversion of local snapshots to API messages."""

import base64
import json
from copy import deepcopy

from . import context


def recent_history(turns, user, limit):
    """Keep complete tool exchanges and a bounded record of earlier work."""
    if context.studio_mode():
        turns = [t for t in context.safe_turns(turns) if t["ops"]]
        if not limit or len(turns) <= limit:
            return turns, user
        state = context.memory(turns, None)
        state["remaining_files"] = []
        return turns[-limit:], context.add_memory(user, state, limit)
    if not limit or len(turns) <= limit:
        return turns, user
    files, checks = {}, []
    for t in turns[:-limit]:
        for op in t["ops"]:
            a, result = op["args"], str(op.get("result", ""))
            if op["tool"] in ("write_file", "edit_file") and not result.startswith(
                ("error:", "FAILED")
            ):
                files[str(a.get("path", ""))[:120]] = None
            elif op["tool"] in ("run", "finish"):
                checks.append(str(a.get("command", "finish"))[:100] + " -> " + result[:220])
    note = (
        "\n\n[harness] Earlier history condensed. Workspace persists. "
        "Use read_file for current source. Earlier modified files: "
        + ", ".join(list(files)[-20:])
        + "\nEarlier checks (may be outdated):\n"
        + "\n".join(checks[-4:])
        + f"\n{len(turns)} replies used, last {limit} follow."
    )
    return turns[-limit:], (
        user + note if isinstance(user, str) else user + [{"type": "text", "text": note}]
    )


def wire(messages, trace):
    out = deepcopy(messages)
    for m in out:
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                    },
                }
                for tc in m["tool_calls"]
            ]
        if isinstance(m.get("content"), list):
            for i, part in enumerate(m["content"]):
                if part["type"] == "image":
                    if m["role"] not in ("user", "tool"):
                        raise ValueError("Only task or tool snapshots may contain local images")
                    path = context.image_path(trace, part["file"])
                    mime = {".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}.get(
                        path.suffix.lower(), "image/jpeg"
                    )
                    data = base64.b64encode(path.read_bytes()).decode()
                    m["content"][i] = {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{data}"},
                    }
    return out
