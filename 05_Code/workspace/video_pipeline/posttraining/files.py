"""Stable project paths and fail-closed readers for the frozen experiments."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

PIPELINE = Path(__file__).resolve().parents[1]
ROOT = PIPELINE.parent
DATASET = ROOT / "dataset"
SHORT = PIPELINE / "motion200"
ARCHIVE = PIPELINE / "archive_motion200_20261218"
RUN = SHORT / "retrain_v3"
BASELINE = SHORT / "archive_cot_trial"
REPORTS = SHORT / "posttraining"
PILOT = PIPELINE / "motion1000"


class IntegrityError(ValueError):
    """An offline check failed. Report the evidence, never modify its source."""


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def local(root: Path, name: str) -> Path:
    """Only resolve relative references into the owning evidence directory."""
    path = Path(name)
    require(name and not path.is_absolute() and ".." not in path.parts, f"Unsafe path: {name}")
    dest = root / path
    require(dest.resolve() == root.resolve() / path, f"Symlink in path: {dest}")
    return dest


def workspace(folder, task):
    require(task not in ("", ".", "..") and Path(task).name == task, f"Invalid task id: {task}")
    return local(folder, task)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line, text in enumerate(stream, 1):
            try:
                yield json.loads(text)
            except ValueError as exc:
                raise IntegrityError(f"{path}:{line}: invalid JSON") from exc


def unique(items, key, label):
    result = {}
    for item in items:
        identity = key(item)
        require(identity not in result, f"{label}: duplicate {identity}")
        result[identity] = item
    return result


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, text):
    """Verify first, publish by a single rename on the destination volume."""
    if path.is_file() and path.read_bytes() == text.encode("utf-8"):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(text)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def save_json(path, data):
    save(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
