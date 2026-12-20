"""Durable boundary between a paid tool call and its committed exchange."""

import json
from pathlib import Path

from .feedback import deliverable, digest


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", errors="backslashreplace") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=1)
    tmp.replace(path)


def append_call(trace, row):
    with (trace / "calls.jsonl").open("a", encoding="utf-8", errors="backslashreplace") as log:
        log.write(json.dumps(row, ensure_ascii=False) + "\n")


class PendingStep:
    """Keep enough data to replay an interrupted edit without asking the model twice."""

    def __init__(self, root: Path):
        self.root = root
        self.path = root / "trace/pending_step.json"
        self.state = None

    def begin(self, step, call_number, inputs, stats, record=None):
        self.state = {"step": step, "call": call_number, "inputs": inputs, "stats": stats, "files": {}}
        if record is not None:
            # The call log is append-only. A crash during that append must not lose the reply.
            self.state["record"] = record
        save(self.path, self.state)

    def before_commit(self, pending, originals):
        if self.state is None:
            return
        for name, body in pending.items():
            entry = self.state["files"].setdefault(name, {"before": originals[name], "versions": []})
            entry["versions"].append(digest(body))
        save(self.path, self.state)

    def recover(self, steps, past):
        if not self.path.is_file():
            return None
        self.state = json.loads(self.path.read_text())
        if self.state["step"] <= steps:
            self.finish()
            return None
        record = self.state.get("record")
        if record is not None:
            if (
                record["step"] != steps + 1
                or record["call"] != self.state["call"]
                or "format_error" in record
            ):
                raise ValueError("Inconsistent pending response.")
            if (past[-1]["call"] if past else 0) == record["call"] - 1:
                append_call(self.path.parent, record)
                past.append(record)
            elif not past or past[-1] != record:
                raise ValueError("Saved response conflicts with the call log.")
        if (
            not past
            or self.state["step"] != steps + 1
            or self.state["call"] != past[-1]["call"]
            or past[-1]["step"] != steps + 1
            or "format_error" in past[-1]
        ):
            raise ValueError("Pending step does not match the call log.")
        restore = {}
        for name, entry in self.state["files"].items():
            path = deliverable(self.root, name)
            current = path.read_text() if path.is_file() else None
            if current == entry["before"]:
                continue
            if digest(current) not in entry["versions"]:
                raise ValueError(
                    f"External change in {name} during interrupted step. Kept current file."
                )
            restore[path] = entry["before"]
        for path, before in restore.items():
            if before is None:
                path.unlink(missing_ok=True)
            else:
                tmp = self.path.with_suffix(".restore")
                tmp.write_text(before)
                tmp.replace(path)
        return self.state

    def finish(self):
        self.path.unlink(missing_ok=True)
        self.state = None


def read_calls(path):
    if not path.exists():
        return []
    rows = []
    with path.open("rb+") as stream:
        while True:
            pos = stream.tell()
            raw = stream.readline()
            if not raw:
                break
            if not raw.endswith(b"\n"):
                # A process killed during append may have left a partial last line.
                try:
                    rows.append(json.loads(raw))
                except ValueError:
                    path.with_suffix(".partial").write_bytes(raw)
                    stream.truncate(pos)
                else:
                    stream.write(b"\n")
                break
            if raw.strip():
                rows.append(json.loads(raw))
    return rows
