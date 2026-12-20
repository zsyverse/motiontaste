"""Validate a complete model response before any tool can change the workspace."""
import json
import re

WRITABLE = re.compile(r"(?:video_plan\.json|src/(?:Shared|Segment_[1-9][0-9]*)\.tsx)")
FIELDS = {"write": ("path", "content"), "edit": ("path", "old", "new")}
STUDIO_TOOLS = {"write", "edit", "finish"}
VIEW_TOOLS = STUDIO_TOOLS | {"view"}


def is_studio(names):
    return set(names) in (STUDIO_TOOLS, VIEW_TOOLS)


class InvalidCall(ValueError):
    """Only small, actionable diagnostics may enter the next request."""

    def __init__(self, kind, message, path=None):
        super().__init__(message)
        self.kind = kind
        self.path = path if isinstance(path, str) and WRITABLE.fullmatch(path) else None


def assistant_text(message):
    """Separate inline thoughts from visible text before constructing any later prompt."""
    content = message.get("content")
    if content is None:
        content = ""
    if isinstance(content, list):
        if not all(isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
                   for p in content):
            raise InvalidCall("schema", "Return text and function calls only.")
        content = "".join(p["text"] for p in content)
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if not isinstance(content, str) or not isinstance(reasoning, str):
        raise InvalidCall("schema", "Return only string content and function calls.")
    if content.lstrip().startswith("<think>"):
        inline, end, rest = content.lstrip()[7:].partition("</think>")
        if not end or (reasoning.strip() and inline.strip() and reasoning.strip() != inline.strip()):
            raise InvalidCall("schema", "Return one complete reasoning block and one valid tool call.")
        reasoning = reasoning if reasoning.strip() else inline.strip()
        content = rest.lstrip()
    try:
        content.encode("utf-8")
        reasoning.encode("utf-8")
    except UnicodeError:
        raise InvalidCall("schema", "Use valid Unicode text.") from None
    return content, reasoning if reasoning.strip() else ""


def _load(text):
    def unique(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError("duplicate JSON key")
        return d
    return json.loads(text, object_pairs_hook=unique)


def _arguments(value, tool, changes, allow_repair):
    if not isinstance(value, str):
        return value
    try:
        return _load(value)
    except (ValueError, RecursionError):
        pass
    # Some non-thinking servers duplicate closing delimiters on a single file.
    # Remove only redundant closers. Never invent missing quotes, content or items.
    if allow_repair and tool in FIELDS:
        text = value.rstrip()
        if text.endswith(("}]}", "]]}")):
            try:
                decoded = _load(text[:-2] if text.endswith("}]}") else text[:-2] + "}")
            except (ValueError, RecursionError):
                decoded = None
            if isinstance(decoded, dict) and set(decoded) <= {"items", "path", "items_note"}:
                items = decoded.get("items")
                if (isinstance(items, list) and len(items) == 1 and isinstance(items[0], dict)
                        and decoded.get("path", items[0].get("path")) == items[0].get("path")
                        and isinstance(decoded.get("items_note", ""), str)):
                    changes.append("redundant_closers")
                    return {"items": items}
    raise InvalidCall("invalid_json", "Use a complete JSON object with correctly escaped string values.")


def _repeating(body):
    """Detect severe repetition in long generated files, including one-line loops."""
    if len(body) < 6000:
        return False
    # Exact windows catch loops without assuming a particular language or newline.
    windows = len(body) - 63
    return len({body[i:i + 64] for i in range(windows)}) < 0.36 * windows


def _strings(obj, fields, label):
    if not isinstance(obj, dict) or not all(isinstance(obj.get(k), str) for k in fields):
        raise InvalidCall("schema", f"{label} needs string fields {', '.join(fields)}.")
    for key in fields:
        try:
            obj[key].encode("utf-8")
        except UnicodeError:
            raise InvalidCall("schema", f"{label}.{key} must be valid UTF-8.") from None


def _check_extra(obj, fields, changes):
    # Historical tools allowed harmless metadata. Never silently change edit semantics.
    for key in set(obj) - set(fields):
        v = obj[key]
        if not (v in ("", None, {}) or (key == "old_unique" and v is True)
                or (key == "replace_all" and v is False)
                or (key in {"note", "label", "id", "content_note", "items_note", "content_type",
                            "extra", "content_meta"} and isinstance(v, str) and len(v) <= 128)):
            raise InvalidCall("schema", "Use only the fields " + ", ".join(fields) + ".")
        if changes is not None and "metadata" not in changes:
            changes.append("metadata")


def batch_items(name, args, changes=None):
    """Validate even when Studio is invoked directly or from a saved trace."""
    if not isinstance(args, dict) or "items" not in args:
        raise InvalidCall("schema", f"{name} takes exactly one argument named items.")
    _check_extra(args, {"items"}, changes)
    items = args["items"]
    if isinstance(items, str) and changes is not None:
        try:
            items = _load(items)
        except (ValueError, RecursionError):
            raise InvalidCall("invalid_json", "items must be a complete JSON array of objects, not a partial string.") from None
        changes.append("encoded_items")
    if not isinstance(items, list) or not items:
        raise InvalidCall("schema", f"{name}.items must be a nonempty array of objects.")
    seen, normalized = set(), []
    for i, item in enumerate(items):
        label = f"{name}.items[{i}]"
        fields = FIELDS[name]
        _strings(item, fields, label)
        _check_extra(item, fields, changes)
        path = item["path"]
        if not WRITABLE.fullmatch(path):
            raise InvalidCall("path", "Use video_plan.json, src/Shared.tsx or src/Segment_<N>.tsx (N starts at 1).")
        if name == "write":
            if path in seen:
                raise InvalidCall("duplicate_path", "Combine each file into one complete write.", path)
            if not item["content"].strip():
                raise InvalidCall("schema", "Supply complete nonempty file content. An unused Shared.tsx may contain export {}.", path)
            seen.add(path)
        elif not item["old"]:
            raise InvalidCall("schema", "edit.old must be a nonempty unique source substring.", path)
        if _repeating(item[fields[-1]]):
            raise InvalidCall("repetition", f"Generated code repeats excessively in {path}. Use a single helper or map and write a shorter file.", path)
        normalized.append({k: item[k] for k in fields})
    return normalized


def view_args(args):
    """The same exclusive choice applies on the wire, in replay and on direct execution."""
    if not isinstance(args, dict) or set(args) not in ({"path"}, {"frame"}):
        raise InvalidCall("schema", 'Call view with only {"frame": 52} or {"path": "src/Segment_1.tsx"}.')
    if "frame" in args:
        if type(args["frame"]) is not int or args["frame"] < 0:
            raise InvalidCall("schema", "view.frame must be a non-negative integer, starting at 0.")
    elif not isinstance(args["path"], str) or not WRITABLE.fullmatch(args["path"]):
        raise InvalidCall("path", "View video_plan.json, src/Shared.tsx or src/Segment_<N>.tsx only.")
    return args


def decode(reply, required, *, finish_reason=None, tokens=0, limit=None, one_observation=False):
    """Return canonical calls plus logged, lossless wire normalizations."""
    studio = is_studio(required)
    changes = []
    truncated = ("your reply was cut off by the output limit. Nothing executed. "
                 "Write one short complete file. Use helpers and map instead of repeating code. "
                 "For a fix use a small edit with a unique old string.")
    if finish_reason == "length":
        raise InvalidCall("truncated", truncated)
    at_limit = bool(limit and tokens >= limit)
    calls = []
    try:
        batch = reply.get("tool_calls") if isinstance(reply, dict) else None
        if not isinstance(batch, list) or not batch:
            raise InvalidCall("missing_call", "Call one of " + ", ".join(required) + ". Use finish alone when ready.")
        for tc in batch:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict) or tc.get("type", "function") != "function":
                raise InvalidCall("schema", "Return a function tool call.")
            name = fn.get("name")
            if not isinstance(name, str) or name not in required:
                path = None
                if studio and name in ("read", "read_file"):
                    try:
                        arg = _arguments(fn.get("arguments"), "", [], False)
                        if isinstance(arg, dict):
                            path = arg.get("path")
                    except InvalidCall:
                        pass
                raise InvalidCall("unknown_tool", "Available tools only: " + ", ".join(required) +
                                  (". Use the supplied source to edit, or write a corrected file." if studio else "."), path)
            args = _arguments(fn.get("arguments"), name, changes, not at_limit)
            if name in FIELDS:
                args = {"items": batch_items(name, args, changes)}
            elif name == "view":
                args = view_args(args)
            elif name == "view_images":
                paths = args.get("paths") if isinstance(args, dict) else None
                if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
                    raise InvalidCall("schema", "view_images needs a nonempty array of string paths.")
            else:
                _strings(args, required[name], name)
                if studio and set(args) != set(required[name]):
                    raise InvalidCall("schema", "finish takes only a short summary string.")
            calls.append({"name": name, "arguments": args})
    except InvalidCall as exc:
        if at_limit and exc.kind in {"invalid_json", "schema", "missing_call"}:
            raise InvalidCall("truncated", truncated) from None
        raise
    kinds = [c["name"] for c in calls]
    if "finish" in kinds and len(calls) != 1:
        raise InvalidCall("schema", "Call finish alone in its own reply.")
    if "view" in kinds and len(calls) != 1:
        raise InvalidCall("schema", "Call view alone for one frame or one source file.")
    if one_observation and any(k in ("run", "view_images") for k in kinds[:-1]):
        raise InvalidCall("schema", "One observation at most, as the last call.")
    return calls, changes
