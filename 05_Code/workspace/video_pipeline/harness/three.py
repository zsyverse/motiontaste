"""Three-tool experiment. Launch as python3 -m harness.three in a separate process."""

import json
from contextlib import contextmanager
from pathlib import Path

from . import context, run, task
from .changes import EditMismatch, prepare_changes
from .feedback import deliverable, diagnose, excerpt, fingerprint, literal_color_errors
from .protocol import STUDIO_TOOLS
from .tools import Workspace


def batch(name, description, fields):
    return dict(
        name=name,
        description=description,
        parameters=dict(
            type="object",
            required=["items"],
            properties={
                "items": dict(
                    type="array",
                    minItems=1,
                    items=dict(
                        type="object",
                        required=fields,
                        properties={k: {"type": "string"} for k in fields},
                    ),
                )
            },
        ),
    )


TOOLS = [
    batch(
        "write",
        "Write one or more complete files. Automatic compilation and previews.",
        ["path", "content"],
    ),
    batch(
        "edit",
        "Apply a batch of exact, unique replacements in order. Automatic previews.",
        ["path", "old", "new"],
    ),
    task.AGENT_TOOLS[-1],
]
SYSTEM = """Design refined motion graphics in Remotion. Only write, edit and finish are available.
Use one concise tool call per reply. The workspace supplies source excerpts, checks and previews automatically.
Deliver all requested actions in the right order, then finish promptly."""


def brief(prompt, width, height, duration_s, media=None):
    from pipeline.contract import media_lines

    provided = ""
    if media:
        provided = task.PROVIDED_IMAGES.format(media=media_lines(media)).replace(
            "`./validate.sh` checks", "Automatic validation checks"
        )
    return f"""## Client brief
{prompt}

## Canvas
{width}×{height}, 30 fps, exactly {duration_s} s ({round(duration_s * 30)} frames).
{provided}
## Delivery
1. Call write with items as a JSON array of objects with path and content. Start with video_plan.json. Keep it concise and match the brief. Use one segment for up to 15 seconds. Each shot lasts at least 1.5 seconds.
2. Write src/Shared.tsx then src/Segment_1.tsx through src/Segment_N.tsx. Each file must be complete. For one self-contained segment, Shared.tsx can be 'export {{}};' and may share a short write with the segment. For larger projects write one file per reply. Use loops, arrays and reusable helpers instead of repeating definitions.
3. Fix specific errors using edit with items [{{path,old,new}}]. Each old string must match exactly once. Use the supplied current source. If the match fails twice, rewrite only the faulty file, more simply.
4. Checks run automatically. Repair REJECT. Inspect the previews for the correct subject, text, order, scale and direction of movement. On ACCEPT call finish alone with a short summary as soon as the brief is met. Explain unresolved REVIEW warnings in the summary. Only finish triggers the final MP4.

## Code and motion
- Each segment draws the entire frame including its background and exports 'export const SegmentScene: React.FC'. Frame zero is local to that segment. Import React from 'react'. Import AbsoluteFill, useCurrentFrame, interpolate, interpolateColors and Easing as needed from 'remotion'. Use interpolate only for numbers, interpolateColors for colors.
- Drive motion with useCurrentFrame(). Spread events over all {round(duration_s * 30)} frames. Stagger repeated events by index. For upward motion decrease y. Clamp bounded interpolation with extrapolateLeft and extrapolateRight set to 'clamp'. CSS scale(1) is actual size. Set pixel sizes via width and height.
- Keep the main action visible within the canvas. Leave 6% margins for titles. Render each required_texts entry verbatim in one text element. Keep quoted text and capitalization exact.
- Put every SVG group, shape and gradient inside a positioned <svg width={{{width}}} height={{{height}}} viewBox="0 0 {width} {height}"> within AbsoluteFill. Use unique IDs. Position HTML text separately above it. No CSS animation, timers, Math.random(), network or external assets beyond any supplied images.
- Generated ./theme exports THEME and CANVAS. Shared.tsx can import ./theme and packages. Segments can also import ./Shared and the preceding segment. No other local imports. Available packages and fonts: {task.AVAILABLE}

""" + task.plan_format()


class Studio(Workspace):
    studio = True
    tools = STUDIO_TOOLS
    last_check = ""
    last_mismatch = None
    journal = None

    def _write(self, a):
        return self.change(a, False)

    def _edit(self, a):
        return self.change(a, True)

    def change(self, a, edit):
        self.last_mismatch = None

        def read_source(path):
            file = deliverable(self.d, path)
            return file.read_text() if file.is_file() else None

        try:
            changes = prepare_changes("edit" if edit else "write", a, read_source)
        except EditMismatch as exc:
            self.last_mismatch = (exc.path, exc.old)
            hint = excerpt(self.d, exc.path, needle=exc.old)
            return {"result": f"error: no changes applied. {exc}\n{hint}"}
        except ValueError as exc:
            return {"result": "error: no changes applied. " + str(exc)[:300]}
        pending = changes.pending
        if not pending:
            tip = (
                "Finish if the preview meets the brief."
                if self.last_check.startswith("verdict: ACCEPT")
                else "Change the failing code."
            )
            return {
                "result": f"error: no changes. Files already contain this version. {tip}\n"
                + self.last_check[:1600]
            }
        plan_path = self.d / "video_plan.json"
        try:
            plan = json.loads(
                pending["video_plan.json"] if "video_plan.json" in pending else plan_path.read_text()
            )
            segments = plan["segments"]
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            segments = None
        if isinstance(segments, list) and segments:
            allowed = {f"src/Segment_{i + 1}.tsx" for i in range(len(segments))}
            existing = {"src/" + f.name for f in (self.d / "src").glob("Segment_*.tsx")}
            extras = sorted(
                p for p in existing.union(pending) if p.startswith("src/Segment_") and p not in allowed
            )
            if extras:
                return {
                    "result": "error: no changes applied. Segment files must match the plan. Check "
                    + ", ".join(extras)[:250]
                }
        elif any(p.startswith("src/Segment_") for p in pending):
            return {
                "result": "error: no changes applied. Write a valid video_plan.json with segments first."
            }
        self._commit(pending, changes.originals)
        self.withdraw()
        (self.d / "out/quality_gate.json").unlink(missing_ok=True)
        try:
            result = self.feedback()
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            result = {"result": "FAILED: automatic check could not complete. " + str(exc)[:300]}
        self.last_check = result["result"]
        return {
            **result,
            "result": "Saved " + ", ".join(pending) + ".\n" + result["result"],
            "state_hash": fingerprint(self.d),
        }

    def _commit(self, pending, originals):
        # Stage every file first. Roll back earlier renames if the filesystem rejects a later one.
        import tempfile

        if self.journal is not None:
            self.journal.before_commit(pending, originals)
        with tempfile.TemporaryDirectory(dir=self.d / "trace", prefix="batch-") as tmp:
            stage = Path(tmp)
            moves = []
            for index, (path, text) in enumerate(pending.items()):
                new = stage / f"new-{index}"
                new.write_text(text)
                old = stage / f"old-{index}" if originals[path] is not None else None
                if old:
                    old.write_text(originals[path])
                moves.append((new, deliverable(self.d, path), old))
            applied = []
            try:
                for new, dest, old in moves:
                    new.replace(dest)
                    applied.append((dest, old))
            except BaseException:
                for dest, old in reversed(applied):
                    if old:
                        old.replace(dest)
                    else:
                        dest.unlink(missing_ok=True)
                raise

    def feedback(self):
        def check(cmd):
            return self._run({"command": "./" + cmd + ".sh"})["result"]

        status = check("compile")
        if not status.startswith("OK"):
            line, column = None, 1
            try:
                json.loads((self.d / "video_plan.json").read_text())
            except json.JSONDecodeError as exc:
                line, column = exc.lineno, exc.colno
            except (OSError, RecursionError):
                pass
            hint = excerpt(self.d, "video_plan.json", line=line, column=column)
            return {"result": status[:1500] + "\n" + hint}
        n = len(json.loads((self.d / "video_plan.normalized.json").read_text())["segments"])
        missing = [
            p
            for p in ["src/Shared.tsx"] + [f"src/Segment_{i + 1}.tsx" for i in range(n)]
            if not (self.d / p).is_file()
        ]
        if missing:
            if "src/Shared.tsx" not in missing:
                errors = self.code_errors(complete=False)
                if errors:
                    return {
                        "result": diagnose(self.d, "FAILED:\n- " + "\n- ".join(errors))
                        + "\nAfter repair, write "
                        + missing[0]
                    }
            theme = (self.d / "src/theme.ts").read_text()
            hints = literal_color_errors(self.d, shared_only=True)
            advice = "\nCheck these calls if used:\n" + "\n".join(hints[:2]) if hints else ""
            return {
                "result": f"{status}\nMissing files: {', '.join(missing)}. Write {missing[0]} next. "
                "Use one file per call for large files." + advice + "\n" + theme[:2200]
            }
        status = check("validate")
        if status != "OK":
            return {"result": diagnose(self.d, status)}
        status = check("audit")
        result = {"result": diagnose(self.d, status)}
        frames = sorted((self.d / "out/audit").glob("frame_*.jpeg"))
        if frames and self.max_images and (self.d / "out/layout_probe.json").is_file():
            picks = [frames[i] for i in context.frame_indices(len(frames), self.max_images)]
            result["result"] += "\nPreview frames: " + ", ".join(f.stem for f in picks)
            images = self._view_images({"paths": [str(f.relative_to(self.d)) for f in picks]})
            if "images" in images:
                result.update(images)
        return result


@contextmanager
def profile(*, system=SYSTEM, tools=TOOLS, workspace=Studio, message=brief):
    """Install a Studio profile for one CLI invocation, then restore its caller's defaults."""
    old = (
        run.AGENT_SYSTEM,
        run.AGENT_TOOLS,
        run.Workspace,
        run.user_message,
        run.REQUIRED,
        context.ACTIVE_TOOLS,
    )
    run.AGENT_SYSTEM, run.AGENT_TOOLS, run.Workspace, run.user_message = (
        system,
        tools,
        workspace,
        message,
    )
    run.REQUIRED = {t["name"]: t["parameters"]["required"] for t in tools}
    context.ACTIVE_TOOLS = tools
    try:
        yield
    finally:
        (
            run.AGENT_SYSTEM,
            run.AGENT_TOOLS,
            run.Workspace,
            run.user_message,
            run.REQUIRED,
            context.ACTIVE_TOOLS,
        ) = old


def main():
    import sys

    with profile():
        run.main(["--max-steps", "15", "--model", "deepseek-flash", *sys.argv[1:]])


if __name__ == "__main__":
    main()
