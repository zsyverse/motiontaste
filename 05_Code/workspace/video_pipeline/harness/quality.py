"""Additional technical gates for Agent previews and the actual delivered video.

These checks measure the visible output. They cannot certify the meaning of a scene.
"""
import json
import re
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageChops

from .task import ROOT
from .feedback import deliverable

SAMPLE = (160, 90)
FRAME_BYTES = SAMPLE[0] * SAMPLE[1] * 3


def issue(gate, code, detail, *, review=False):
    key = "soft" if review else "hard"
    message = f"[{code}] {detail}"
    if message not in gate.setdefault(key, []):
        gate[key].insert(0, message)
    if not review:
        gate["verdict"] = "reject"
    elif gate["verdict"] == "accept":
        gate["verdict"] = "review"


def _changed(a, b):
    r, g, blue = ImageChops.difference(a, b).split()
    return sum(ImageChops.lighter(ImageChops.lighter(r, g), blue).histogram()[13:])


def motion(frames, fps=30):
    """Scan in time order, accumulating slow changes against the last distinct frame."""
    previous = None
    start = last = anchor = peak = visible = changes = hold = count = 0
    for index, image in frames:
        count += 1
        if image.size != SAMPLE or image.mode != "RGB":
            image = image.convert("RGB").resize(SAMPLE, Image.Resampling.BOX)
        # A full-frame flat fill (even if changing color) has no discernible subject.
        visible += int(any(hi - lo >= 16 for lo, hi in image.getextrema()))
        if previous is None:
            start = last = anchor = index
            previous = image
            continue
        delta = _changed(previous, image)
        peak = max(peak, delta)
        if delta >= 6:
            changes += 1
            hold = max(hold, last - anchor)
            previous, anchor = image, index
        last = index
    return {"samples": count, "visible": visible, "changes": changes, "peak_changed_pixels": peak,
            "span_s": round((last - start) / fps, 3), "longest_hold_s": round(max(hold, last - anchor) / fps, 3)}


def check_motion(gate, stats, label):
    gate[label] = stats
    if stats["samples"] < 2:
        issue(gate, "missing_frames", "Not enough frames to check motion.")
    elif not stats["visible"]:
        issue(gate, "blank_video", "All frames are nearly uniform. Check the scene bounds, opacity and SVG parent.")
    elif not stats["changes"]:
        issue(gate, "static_video", "No visible motion detected. Drive the main subject with useCurrentFrame().")
    elif stats["longest_hold_s"] >= max(2.5, 0.6 * stats["span_s"]):
        issue(gate, "long_hold", f"Almost no movement for {stats['longest_hold_s']}s. Check that the main action is visible throughout.", review=True)
    elif stats["visible"] * 3 < stats["samples"]:
        issue(gate, "mostly_blank", "The subject is missing for most sampled frames.", review=True)


def _jpeg_frames(files):
    for i, file in sorted(files.items()):
        with Image.open(file) as picture:
            yield i, picture


def check_bounds(gate, probe, width, height):
    # One crop may be a transition. Only report persistent issues for human review.
    outside, clipped, large, text = [], [], [], []
    for frame, data in probe.items():
        boxes = data.get("svgBounds") or {}
        total, off = boxes.get("total", 0), boxes.get("outside", 0)
        if off >= 12 and off >= total * 0.8:
            outside.append((int(frame), off, total))
        if boxes.get("cropped", 0):
            clipped.append(int(frame))
        ratio = data.get("maxTransformRatio", 0)
        if ratio > 8:
            large.append((ratio, int(frame)))
        for t in data["texts"]:
            if t.get("opacity", 0) >= 0.7 and t.get("visibleRatio", 1) < 0.9:
                text.append((t["visibleRatio"], int(frame), t))
    if len(outside) >= 0.6 * len(probe) and outside:
        frame, off, total = max(outside, key=lambda x: x[1])
        issue(gate, "offscreen_shapes", f"Frame {frame}: {off}/{total} SVG shapes lie outside the canvas. "
              f"Check translations, centers and radii against x=0..{width}, y=0..{height}.", review=True)
    if len(clipped) >= 0.6 * len(probe) and clipped:
        issue(gate, "cropped_shapes", f"Large SVG shapes are cut by the frame in {len(clipped)} previews. "
              "Keep the main subject within the frame including its radius.", review=True)
    if large and len(large) >= 0.4 * len(probe):
        ratio, frame = max(large)
        issue(gate, "oversized_transform", f"Frame {frame}: a transformed layer spans {ratio:g} times the canvas. "
              "CSS scale(1) is full size. Set pixels via width and height. Clamp progress to [0,1].", review=True)
    if text and any("[text_clipped]" in s or "[required_text_faint]" in s for s in gate.get("hard", [])):
        ratio, frame, t = min(text, key=lambda item: abs(item[0] - 0.5))
        issue(gate, "text_bounds", f"Frame {frame}: {str(t.get('text', ''))[:60]!r} has bounds "
              f"x={t['x']}..{t['x'] + t['w']}, y={t['y']}..{t['y'] + t['h']} on {width}x{height}. "
              f"{ratio:.0%} visible. Reposition or reduce its size. Check parent clips.")


SINGLE_AXIS = re.compile(
    r"\btransform\s*(?::|=\s*\{)\s*`[^`]{0,240}?\btranslate([XY]?)\(\s*"
    r"\$\{\s*(\w{1,60})\s*\}\s*(?:px|%)?\s*\)"
)


def check_axis(root, gate):
    """A one-argument translate moves along X. A conflicting name merits review only."""
    for f in [root / "src/Shared.tsx", *sorted((root / "src").glob("Segment_*.tsx"))]:
        if not f.is_file():
            continue
        code = deliverable(root, "src/" + f.name).read_text()
        for match in SINGLE_AXIS.finditer(code):
            axis, name = match[1] or "X", match[2]
            hint = name[-1].upper()
            if (hint not in ("X", "Y") or axis == hint or
                    not (name[-1].isupper() or len(name) == 1 or name in ("dx", "dy") or name[-2] == "_")):
                continue
            line = code.count("\n", 0, match.start()) + 1
            issue(gate, "translation_axis", f"src/{f.name} line {line}: translate{match[1]} with one argument "
                  f"moves on {axis}, but {name} suggests {hint}. Check the requested direction. "
                  "Use translate(x, y) in SVG. Upward motion decreases y.", review=True)
            return


def check_literal_copy(root, gate):
    """The model's plan can silently change the client's quoted capitalization."""
    if not (root / "task.json").is_file() or not (root / "video_plan.json").is_file():
        return
    request = json.loads((root / "task.json").read_text()).get("prompt", "")
    phrases = re.findall(r'["“「]([^"”」\n]{1,100})["”」]', request)
    plan = json.loads((root / "video_plan.json").read_text())
    expected = {str(t.get("text", "")) for s in plan["segments"] for sh in s["shots"]
                for t in sh.get("required_texts", []) if isinstance(t, dict)}
    for phrase in phrases:
        if phrase not in expected and any(t.casefold() == phrase.casefold() for t in expected):
            issue(gate, "quoted_copy", f"Plan changes the capitalization of {phrase!r}. "
                  "Check the exact client copy in the plan and the rendered text.", review=True)


def preview(root, gate, width, height):
    """Use the same renderer pass as the layout audit, no additional model or browser."""
    out = root / "out"
    if gate.get("reasons"):
        try:
            report = json.loads((out / "audit_render.json").read_text())
            if report.get("ok") is False:
                lead = (report.get("failures") or [report])[0]
                message = str(lead.get("message", ""))[:750]
                if message:
                    gate["reasons"].insert(0, "Render failed: " + message)
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        gate["verdict"] = "reject"
        return gate
    try:
        report = json.loads((out / "audit_render.json").read_text())
        probe = json.loads((out / "layout_probe.json").read_text())
        files = {int(p.stem[6:]): p for p in (out / "audit").glob("frame_*.jpeg")}
        if (report.get("ok") is not True or not isinstance(probe, dict)
                or len(files) != gate["frames"] or report["smokeFrames"] != len(files)
                or set(probe) != {str(i) for i in files} or not files):
            raise ValueError("missing or inconsistent samples")
        bad = {}
        for i in sorted(files):
            row = probe[str(i)]
            if (row.get("frame") != i or row.get("error") or (row.get("width"), row.get("height")) != (width, height)
                    or not isinstance(row.get("invalidSvgTags"), dict) or not isinstance(row.get("texts"), list)
                    or not isinstance(row.get("grid"), list)):
                raise ValueError(f"incomplete layout data at frame {i}")
            if row["invalidSvgTags"]:
                bad[i] = row["invalidSvgTags"]
        if bad:
            index = next(iter(bad))
            tags = ", ".join(str(t)[:20] for t in list(bad[index])[:6])
            issue(gate, "invalid_svg_namespace",
                  f"Frame {index}: {tags} outside SVG ({len(bad)} frames). Wrap these shapes in "
                  f'<svg width={{{width}}} height={{{height}}} viewBox="0 0 {width} {height}"> inside AbsoluteFill. '
                  "Keep HTML titles outside the svg.")
        check_motion(gate, motion(_jpeg_frames(files)), "preview_motion")
        check_bounds(gate, probe, width, height)
        check_axis(root, gate)
        check_literal_copy(root, gate)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, Image.DecompressionBombError) as exc:
        issue(gate, "invalid_probe", "Cannot verify preview frames: " + str(exc)[:200])
    return gate


def _binary(name):
    exe = shutil.which(name)
    if exe:
        return exe
    for path in sorted((ROOT / "node_modules/@remotion").glob(f"compositor-*/{name}")):
        if path.is_file():
            return str(path)
    raise FileNotFoundError(f"{name} is required for MP4 verification")


def _stream_frames(stream):
    i = 0
    while data := stream.read(FRAME_BYTES):
        if len(data) != FRAME_BYTES:
            raise ValueError("partial decoded frame")
        yield i, Image.frombytes("RGB", SAMPLE, data)
        i += 1


def movie(path: Path, gate: dict, width: int, height: int, frame_count: int, fps: int = 30):
    """Decode the H.264 output and count the actual frames, independent of container metadata."""
    try:
        probe = subprocess.run([_binary("ffprobe"), "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=width,height,avg_frame_rate,duration,codec_name",
                                "-of", "json", str(path)], capture_output=True, timeout=60, check=True)
        info = json.loads(probe.stdout)["streams"][0]
        gate["video_stream"] = info
        if (info["width"], info["height"]) != (width, height) or Fraction(info["avg_frame_rate"]) != fps:
            raise ValueError(f"expected {width}x{height}, {fps}fps")
        if info.get("codec_name") != "h264" or abs(float(info["duration"]) * fps - frame_count) > 0.5:
            raise ValueError(f"expected H.264 with duration {frame_count}/{fps}s")
        # Bound disk use even if the container has invalid duration metadata.
        with tempfile.TemporaryFile() as stream:
            subprocess.run([_binary("ffmpeg"), "-nostdin", "-v", "error", "-xerror", "-i", str(path),
                            "-map", "0:v:0", "-vf", f"scale={SAMPLE[0]}:{SAMPLE[1]}:flags=area",
                            "-fps_mode", "passthrough", "-frames:v", str(frame_count + 1), "-pix_fmt", "rgb24",
                            "-f", "rawvideo", "pipe:1"], stdout=stream, stderr=subprocess.PIPE, timeout=300, check=True)
            stream.seek(0)
            stats = motion(_stream_frames(stream), fps)
        if stats["samples"] != frame_count:
            raise ValueError(f"decoded {stats['samples']} frames, expected {frame_count}")
        check_motion(gate, stats, "video_motion")
    except (OSError, KeyError, TypeError, IndexError, ValueError, ZeroDivisionError, subprocess.SubprocessError) as exc:
        why = exc.stderr.decode(errors="replace") if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
        issue(gate, "invalid_mp4", "Cannot verify the full MP4: " + why[:260])
    return gate
