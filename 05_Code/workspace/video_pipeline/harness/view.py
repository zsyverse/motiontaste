"""Read-only observations for the four-tool Studio."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from pipeline.contract import contract_of, workspace_media

from .feedback import deliverable, excerpt, fingerprint
from .task import ROOT

SOURCE_LIMIT = 3600


def source(ws, path):
    file = deliverable(ws.d, path)
    if not file.is_file():
        return {"result": f"error: {path} is missing. Use write to create it."}
    if not file.stat().st_size:
        return {"result": f"error: {path} is empty. Use write to supply a complete file."}
    location = {}
    if ws.last_mismatch and ws.last_mismatch[0] == path:
        location = {"needle": ws.last_mismatch[1]}
    elif match := re.search(re.escape(path) + r"\((\d+),(\d+)\)", ws.last_check):
        location = {"line": int(match[1]), "column": int(match[2])}
    elif match := re.search(r"Current " + re.escape(path) + r" \(near line (\d+)\)", ws.last_check):
        location = {"line": int(match[1])}
    text = excerpt(ws.d, path, budget=SOURCE_LIMIT, show_range=True, **location)
    if not text:
        return {"result": f"error: unable to read {path} as UTF-8."}
    return {
        "result": "Viewed source " + text,
        "state_hash": fingerprint(ws.d),
        "view": {"origin": "source", "sha256": hashlib.sha256(text.encode()).hexdigest()},
    }


def version(root):
    """Cache identity also covers the immutable canvas and any supplied image bytes."""
    digest = hashlib.sha256((root / "contract.json").read_bytes())
    for item in workspace_media(root):
        name = Path(item["sandbox_path"])
        public = root / "public"
        file = public / name
        if name.is_absolute() or ".." in name.parts or file.resolve() != file:
            raise ValueError("Unsafe media path")
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return fingerprint(root), digest.hexdigest()


def render_one(ws, frame):
    """Use finish's clean build inputs. Only request a still, never publish its scratch outputs."""
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="view-", dir=cache) as tmp:
        builder = ws._clean_workspace(Path(tmp))
        errors = builder.validation_errors()
        if errors:
            raise ValueError("Cannot preview this version. " + "\n".join(errors[:3])[:750])
        status = builder._run({"command": f"./check.sh {frame}"})["result"]
        image = builder.d / f"out/stills/frame_{frame:05d}.jpeg"
        if not status.startswith("exit=0\n") or not image.is_file() or image.resolve() != image:
            raise ValueError(f"Frame {frame} could not be rendered. " + status[-450:])
        return image.read_bytes()


class Frames:
    """An instance owns one workspace revision. Never trust old out/ files on resume."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.key = None
        self.images = {}

    def remember_audit(self, root):
        # Only a successful automatic preview for this revision may seed the cache.
        out = root / "out"
        try:
            report = json.loads((out / "audit_render.json").read_text())
            if report.get("ok") is not True or report.get("stage") != "smoke-only":
                return
            probe = json.loads((out / "layout_probe.json").read_text())
            self.key = version(root)
            for key in probe:
                frame = int(key)
                file = out / f"audit/frame_{frame:05d}.jpeg"
                if file.is_file() and file.resolve() == file:
                    self.images[frame] = ("audit", file.read_bytes())
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            # A cache problem must not turn a completed edit into an automatic check failure.
            self.clear()

    def observe(self, ws, frame):
        total = round(contract_of(ws.d)[0] * 30)
        if frame >= total:
            return {"result": f"error: frame out of range. Use a global frame from 0 to {total - 1}."}
        if ws.max_images < 1:
            return {"result": "error: No image slot remains after task references. Use view with path."}
        if not deliverable(ws.d, "video_plan.json").is_file():
            return {"result": "error: video_plan.json is missing. Write the plan first."}
        key = version(ws.d)
        if key != self.key:
            self.clear()
            self.key = key
        if frame in self.images:
            origin, data = self.images[frame]
        else:
            try:
                data = render_one(ws, frame)
            except ValueError as exc:
                return {"result": f"error: {exc}"[:850]}
            if key != version(ws.d):
                return {
                    "result": "error: Workspace changed during rendering. Request this frame again."
                }
            origin = "render"
        if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
            self.images.pop(frame, None)
            return {"result": "error: invalid JPEG. Request this frame again."}
        folder = "audit" if origin == "audit" else "stills"
        image = ws._snapshot(f"out/{folder}/frame_{frame:05d}.jpeg", data)
        if origin == "render":
            self.images[frame] = ("cache", data)
        return {
            "result": f"Viewed frame {frame} ({frame / 30:.3f}s, global 0–{total - 1}).",
            "images": [image],
            "state_hash": key[0],
            "view": {"origin": origin, "sha256": hashlib.sha256(data).hexdigest()},
        }
