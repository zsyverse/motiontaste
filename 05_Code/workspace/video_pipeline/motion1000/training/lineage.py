"""Bind each stage to the exact parent artifacts. Never guess a latest checkpoint."""

from pathlib import Path

from .data import ARCHIVES, digest, read, require


def artifacts(folder):
    files = {
        p.name: digest(p)
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix in {".safetensors", ".json", ".jinja", ".txt"}
    }
    require(any(n.endswith(".safetensors") for n in files), "Missing weights")
    return files


def parent_info(path, stage, *, check_weights=True):
    run = read(path / "complete.json")
    require(run["stage"] == stage and run["archives"] == ARCHIVES, "Unexpected stage or release")
    if check_weights:
        require(artifacts(path / "model") == run["files"], "Parent weights or config changed")
    return run


def source(stage, parent, probe, *, check_weights=True):
    before = {"single": None, "agent": "single", "repair": "agent"}[stage]
    if not before:
        require(parent is None, "Single starts from the base")
        return None
    require(parent is not None, f"Pass --parent pointing to the {before} run")
    record = parent_info(Path(parent), before, check_weights=check_weights)
    require(record["method"] == "full", "Expected full-parameter SFT")
    require(probe or not record["probe"], "A smoke run cannot initialize a production run")
    return digest(parent / "complete.json")
