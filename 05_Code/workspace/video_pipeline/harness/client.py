"""OpenAI-compatible request builder, transport and response normalization."""

import itertools
import re

from . import protocol

_RR = itertools.count()


class ModelError(Exception):
    """kind：context_limit（不重试）/ format（带说明重问）/ api（重试）。"""

    def __init__(self, kind: str, msg: str, record: dict | None = None):
        super().__init__(msg)
        self.kind, self.record = kind, record or {}


def request_body(messages, args, reply_limit, tools):
    payload = {
        "model": args.model,
        "messages": messages,
        "tools": [{"type": "function", "function": t} for t in tools],
        "temperature": args.temperature,
        "max_tokens": reply_limit or args.max_tokens,
    }
    if args.model.lower().startswith("qwen"):
        payload["chat_template_kwargs"] = {"enable_thinking": not args.no_thinking}
        payload["top_p"] = 0.95
        penalty = getattr(args, "repetition_penalty", None)
        if penalty is not None:
            payload["repetition_penalty"] = penalty
        if getattr(args, "seed", None) is not None:
            payload["seed"] = args.seed
    if args.no_thinking and args.model.lower().startswith("deepseek"):
        payload["thinking"] = {"type": "disabled"}
    elif args.reasoning_effort:
        payload["reasoning_effort"] = args.reasoning_effort
    return payload


def ask(messages, args, reply_limit, *, http, tools, required):
    """Send one call through the caller's transport, including any budget meter."""
    urls = [u.strip().rstrip("/") for u in args.base_url.split(",") if u.strip()]
    payload = request_body(messages, args, reply_limit, tools)
    try:
        r = http.post(
            f"{urls[next(_RR) % len(urls)]}/chat/completions",
            json=payload,
            timeout=1800,
            headers={"Authorization": f"Bearer {args.api_key}"},
        )
    except http.RequestException as e:
        raise ModelError("api", str(e)[:300]) from e
    if r.status_code == 400 and re.search(
        r"context length|maximum context|too long|input tokens", r.text, re.I
    ):
        raise ModelError("context_limit", r.text[:300])
    if r.status_code != 200:
        raise ModelError("api", f"HTTP {r.status_code}: {r.text[:300]}")
    try:
        data = r.json()
        choice = data["choices"][0]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise ModelError("api", f"HTTP 200 without choices: {r.text[:300]}") from e
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise ModelError("api", "Missing assistant message.")
    msg, usage = choice["message"], data.get("usage") or {}
    try:
        counts = {k: int(usage.get(k) or 0) for k in ("prompt_tokens", "completion_tokens")}
    except (TypeError, ValueError, AttributeError, OverflowError):
        raise ModelError("api", "Invalid response usage.") from None
    rec = {
        **counts,
        "finish_reason": choice.get("finish_reason"),
        "reply": {
            "content": msg.get("content"),
            "reasoning_content": msg.get("reasoning_content") or msg.get("reasoning"),
            "tool_calls": msg.get("tool_calls"),
        },
    }
    try:
        calls, changes = protocol.decode(
            msg,
            required,
            finish_reason=rec["finish_reason"],
            tokens=counts["completion_tokens"],
            limit=payload["max_tokens"],
            one_observation=args.one_observation,
        )
        content, reasoning = protocol.assistant_text(msg)
        if content != (msg.get("content") or ""):
            rec["raw_content"] = msg.get("content")
        rec["reply"].update(content=content, reasoning_content=reasoning)
    except protocol.InvalidCall as exc:
        rec["error_kind"] = exc.kind
        if exc.path:
            rec["repair_path"] = exc.path
        raise ModelError("format", str(exc), rec) from None
    if changes:
        rec["normalizations"] = changes
    return reasoning.strip() or content.strip(), calls, rec
