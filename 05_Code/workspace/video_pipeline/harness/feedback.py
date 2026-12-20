"""Bounded repair context and progress checks for agent tool exchanges."""
import hashlib
import json
import re
from difflib import get_close_matches

from .protocol import WRITABLE

TS_ERROR = re.compile(r"(src/(?:Shared|Segment_\d+)\.tsx)\((\d+),(\d+)\): error TS\d+: [^\n]+")
COLOR_CALL = re.compile(
    r"""\binterpolate\s*\(\s*[^,;]{1,160},\s*\[[^\]]{1,320}\]\s*,\s*\[\s*['"]\s*(?:#|rgb|hsl)"""
)


def literal_color_errors(root, shared_only=False):
    """Remotion permits strings in TypeScript, but its numeric interpolator throws at render time."""
    errors = []
    paths = [root / "src/Shared.tsx"]
    if not shared_only:
        paths.extend(sorted((root / "src").glob("Segment_*.tsx")))
    for path in paths:
        name = "src/" + path.name
        if not WRITABLE.fullmatch(name) or not path.is_file() or path.is_symlink():
            continue
        text = deliverable(root, name).read_text()
        if "Easing.step1" in text or not re.search(r"""import\s*{[^}]*\binterpolate\b[^}]*}\s*from\s*['"]remotion['"]""", text):
            continue
        for match in COLOR_CALL.finditer(text):
            pos = match.start()
            prefix = text[text.rfind("\n", 0, pos) + 1:pos]
            if "//" in prefix or "/*" in prefix or prefix.lstrip().startswith("*"):
                continue
            line = text.count("\n", 0, pos) + 1
            errors.append(f"{name}({line},{len(prefix)+1}): [color_interpolation] "
                          "Replace interpolate with interpolateColors from 'remotion' for this color range. "
                          "Keep only the first three arguments. Keep numeric interpolations unchanged.")
            if len(errors) == 6:
                return errors
    return errors


def deliverable(root, path):
    if not isinstance(path, str) or not WRITABLE.fullmatch(path):
        raise ValueError("Unsupported delivery path")
    file = root / path
    if file.is_symlink() or file.parent.is_symlink() or file.resolve() != root.resolve() / path:
        raise ValueError("Only regular files in this workspace are allowed")
    return file


def excerpt(root, path, *, line=None, column=1, needle="", budget=1200, show_range=False):
    """Verbatim, unnumbered text so an edit can match it, even for minified files."""
    try:
        file = deliverable(root, path)
        if not file.is_file():
            return f"{path} is missing. Create it with write."
        text = file.read_bytes().decode("utf-8") if show_range else file.read_text()
    except (ValueError, OSError):
        return ""
    lines = text.splitlines(keepends=True)
    if not lines:
        return f"{path} is empty. Supply a complete file with write."
    if needle and line is None:
        # Bound fuzzy lookup to a single short line, even if 'old' is an entire file.
        probe = max((s.strip() for s in needle.splitlines()[:8]), key=len, default="")[:150]
        candidates = [s.strip()[:150] for s in lines]
        if probe:
            idx = next((i for i, s in enumerate(lines) if probe in s), None)
            if idx is None:
                close = get_close_matches(probe, candidates, n=1, cutoff=0.38)
                idx = candidates.index(close[0]) if close else 0
            line = idx + 1
            column = max(1, lines[idx].find(probe) + 1)
    idx = max(0, min(len(lines) - 1, (line or 1) - 1))
    center = sum(map(len, lines[:idx])) + max(0, min(column - 1, len(lines[idx])))
    start = max(0, min(len(text) - budget, center - budget // 2))
    end = start + budget
    if start and "\n" in text[start:center]:
        start = text.index("\n", start, center) + 1
    if end < len(text) and "\n" in text[center:end]:
        end = text.rindex("\n", center, end)
    if show_range:
        first = text.count("\n", 0, start) + 1
        last = first + max(0, len(text[start:end].splitlines()) - 1)
        extent = "excerpt" if start or end < len(text) else "complete"
        return f"{path} ({extent}, lines {first}-{last} of {len(lines)}):\n" + text[start:end]
    return f"Current {path} (near line {idx + 1}):\n" + text[start:end]


def source_hint(root, status, path=None, budget=1250):
    match = re.search(r"(src/(?:Shared|Segment_\d+)\.tsx)\((\d+),(\d+)\): (?:error TS|\[color_interpolation\])", status)
    if match and (not path or match[1] == path):
        return excerpt(root, match[1], line=int(match[2]), column=int(match[3]), budget=budget)
    if path:
        return excerpt(root, path, budget=budget)
    forbidden = re.search(r"\b((?:Shared|Segment_\d+)\.tsx): (Math\.random|CSS transition|CSS animation|timers|import from)", status)
    if forbidden:
        needle = {"CSS transition": "transition:", "CSS animation": "animation:",
                  "timers": "setTimeout", "import from": "import "}.get(forbidden[2], forbidden[2])
        return excerpt(root, "src/" + forbidden[1], needle=needle, budget=budget)
    if any(key in status for key in ("invalid_svg_namespace", "interpolateColors", "Non-numeric strings", "outputRange")):
        svg = "invalid_svg_namespace" in status
        paths = sorted((root / "src").glob("Segment_*.tsx")) + [root / "src/Shared.tsx"]
        for f in paths:
            name = f"src/{f.name}"
            if not WRITABLE.fullmatch(name) or not f.is_file() or f.is_symlink():
                continue
            text = deliverable(root, name).read_text()
            found = (re.search(r"<(?:g|circle|path|rect|ellipse|defs|text)\b", text) if svg else
                     COLOR_CALL.search(text) or re.search(r"\binterpolate\(", text))
            if found:
                return excerpt(root, name, line=text.count("\n", 0, found.start()) + 1, budget=budget)
    return ""


def nearby_definition(lines, index):
    """Keep enough verbatim context to select one of two identical definitions."""
    for k in range(1, 5):
        nearby = "\n".join(lines[max(0, index-k):index+k+1]).strip("\n")
        if "\n".join(lines).count(nearby) == 1:
            break
    return nearby[:210] if lines[index].strip() in nearby[:210] else "\n".join(lines[index:index+3])[:210]


def declarations(root, status):
    """Show top-level definitions related to missing names and duplicate declarations."""
    found, hints = set(), []
    for problem in TS_ERROR.finditer(status):
        error = problem[0]
        name = re.search(r"(?:Cannot find name|Cannot redeclare block-scoped variable|declares|"
                         r"Block-scoped variable|has no exported member) '([A-Za-z_$][\w$]*)'", error)
        if not name or name[1] in found:
            continue
        symbol = name[1]
        found.add(symbol)
        shared = "src/Shared.tsx"
        path = problem[1] if "TS2451" in error or "TS2448" in error else shared
        try:
            lines = deliverable(root, path).read_text().splitlines()
        except (ValueError, OSError):
            continue
        rx = re.compile(r"^(export\s+)?(?:const|let|var|function|class|type|interface|enum)\s+" + re.escape(symbol) + r"\b")
        matches = [(i, line) for i, line in enumerate(lines) if rx.match(line)]
        if len(matches) > 1:
            hints.append(f"{symbol} is declared multiple times in {path}. Keep the first valid definition.")
            for i, line in matches[:2]:
                hints.append(f"Line {i+1}:\n{nearby_definition(lines, i)}")
        elif matches and "TS2448" in error:
            i, line = matches[0]
            hints.append(f"Move {path} line {i+1} above its first use on line {problem[2]}:\n{line[:150]}")
        elif matches and problem[1] != shared:
            i, line = matches[0]
            if "TS2459" in error or "TS2305" in error:
                hints.append(f"Export {symbol} at {shared} line {i+1}: {line[:125]}")
            else:
                what = "Import" if line.startswith("export ") else "Export it here and import"
                hints.append(f"{shared} line {i+1}: {line[:125]}\n{what} {symbol} from './Shared' in {problem[1]}.")
                source = deliverable(root, problem[1])
                if source.is_file():
                    imports = re.search(r"""import\s*\{[^}]{1,220}\}\s*from\s*['"]\./Shared['"];?""", source.read_text())
                    if imports:
                        hints.append("Add the name to this import:\n" + imports[0])
        elif "TS2305" in error and "./Shared" in error:
            hints.append(f"Restore {symbol} in src/Shared.tsx as a named export or update imports and uses together.")
        if len(hints) >= 6:
            break
    return "\n".join(hints)[:950]


def diagnose(root, status):
    """Keep the lead failure and give the model a small concrete edit target."""
    head = status[:2200]
    src = source_hint(root, head)
    hints = []
    if "Math.random() is not allowed" in head:
        hints.append("Import random from 'remotion' and call random(i * 3 + 1), random(i * 3 + 2), etc. Use stable seeds.")
    if any(tag in head for tag in ("[long_hold]", "[static_video]", "[offscreen_shapes]")):
        try:
            total = round(30 * float(json.loads((root / "contract.json").read_text())["duration_s"]))
            hints.append(f"Use the full {total}-frame timeline at 30 fps. Check when each motion ends. "
                         "Keep the main action in view and stagger repeated events across the requested duration.")
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if "[color_interpolation]" not in head and ("outputRange" in head or "Non-numeric strings" in head or ("interpolate(" in src and
            ("Type 'string' is not assignable to type 'number'" in head or "color string" in head.lower()))):
        hints.append("interpolate takes numeric ranges only. For color strings use interpolateColors from 'remotion'.")
    if "ExtrapolateType" in head:
        hints.append("For interpolate use extrapolateLeft: 'clamp', extrapolateRight: 'clamp'.")
    if re.search(r"Cannot find name '(AbsoluteFill|useCurrentFrame|Easing|interpolate|interpolateColors)'|@remotion/absolute-fill", head):
        hints.append("Import AbsoluteFill, useCurrentFrame, Easing, interpolate and interpolateColors as needed from 'remotion'.")
    if "THEME" in head or "CANVAS" in head or "Property 'accent'" in head:
        hints.append("Import THEME and CANVAS from './theme'. Use THEME.palette.accent for the accent.")
    if "TS2451" in head:
        hints.append("Keep one declaration per name. Include a unique adjacent line in old if the duplicates are identical.")
    if "TS17001" in head:
        hints.append("Keep exactly one value per JSX attribute on this element. Remove the duplicate in one edit.")
    prop = re.search(r"Property '([\w$]+)' does not exist on type 'IntrinsicAttributes", head)
    if prop:
        hints.append(f"Remove the unsupported JSX prop '{prop[1]}' or declare it in the component and apply it inside.")
    if "TS1005" in head or "TS1160" in head:
        problem = TS_ERROR.search(head)
        if problem:
            try:
                lines = deliverable(root, problem[1]).read_text().splitlines()
            except (OSError, ValueError):
                lines = []
            end = min(len(lines), int(problem[2]) - 1)
            for i in range(end - 1, max(-1, end - 45), -1):
                if lines[i].replace("\\`", "").count("`") % 2:
                    hints.append(f"Check for an unclosed template string before the reported error at line {i+1}:\n"
                                 + "\n".join(lines[i:i+3])[:320])
                    break
    if "error TS" in head:
        extra = declarations(root, head)
        if extra:
            hints.append(extra)
    if src:
        hints.append(src)
    return "\n".join([head, *hints])


def outcome(text):
    text = str(text or "").split("\n[harness]")[0]
    return text.partition("\n")[2] if text.startswith("Saved ") else text


def failed(text):
    result = outcome(text)
    return result.startswith(("error:", "FAILED", "verdict: REJECT")) or bool(re.match(r"exit=[1-9]", result))


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def fingerprint(root):
    files = [root / "video_plan.json", root / "src/Shared.tsx", *sorted((root / "src").glob("Segment_*.tsx"))]
    return digest({f.relative_to(root).as_posix(): f.read_text() for f in files
                   if f.is_file() and not f.is_symlink() and WRITABLE.fullmatch(f.relative_to(root).as_posix())})


class Progress:
    """Warn before stopping. Compare actual deliverables, not boilerplate in results."""
    def __init__(self):
        self.states = []
        self.repeats = self.alternations = self.unchanged = 0
        self.last = self.last_fault = None
        self.error_count = 0

    def observe(self, op):
        if op["tool"] in ("view_images", "view"):
            return None
        result = outcome(op.get("result"))
        lead = TS_ERROR.search(result)
        first = lead[0][:200] if lead else "\n".join(result.splitlines()[:2])[:250]
        key = (op["tool"], digest(op["args"]), first) if failed(result) else None
        self.repeats = self.repeats + 1 if key and key == self.last else int(bool(key))
        self.last = key
        # The agent may tweak a different literal on each attempt without touching
        # the actual fault. A shorter error list is evidence of progress.
        fault = first if key and op["tool"] in ("write", "edit") else None
        count = len(re.findall(r"(?m)^- (?:src/|\[must fix\])", result))
        if fault and fault == self.last_fault and count >= self.error_count:
            self.unchanged += 1
        else:
            self.unchanged = int(bool(fault))
        self.last_fault, self.error_count = fault, count
        if op.get("state_hash") and op["tool"] in ("write", "edit") and str(op.get("result")).startswith("Saved "):
            self.states = (self.states + [op["state_hash"]])[-4:]
            if len(self.states) == 4 and self.states[:2] == self.states[2:] and self.states[0] != self.states[1]:
                self.alternations += 1
            else:
                self.alternations = 0
        else:
            self.states = []
            self.alternations = 0
        if self.repeats >= 3:
            return "repeated_failure"
        if self.alternations:
            return "alternating_versions"
        if self.unchanged >= 4:
            return "unchanged_error"
        return None

    @property
    def stuck(self):
        return self.repeats >= 5 or self.alternations >= 3 or self.unchanged >= 6
