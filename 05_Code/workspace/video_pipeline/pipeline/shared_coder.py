"""共享组件生成 + 各处共用的代码检查。

- generate_shared_assets：每个共享组件单独一次调用、单独一个 Shared_<名称>.tsx，过不了就放弃它；
- _lint_common：禁用写法的静态检查（@keyframes、CSS transition、计时器、Math.random 等）；
- _run_tsc_check：`tsc --noEmit` 类型检查；
- _autofix_static_file：把裸 `src="assets/..."` 改成 `staticFile("assets/...")`。
"""

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .llm import chat_completion_ex

ROOT_DIR = Path(__file__).resolve().parent.parent
TSC_BIN = ROOT_DIR / "node_modules" / ".bin" / "tsc"


def _extract_code(raw: str) -> str:
    text = raw.strip()
    m = re.search(r"<code>\s*(.*?)\s*</code>", text, re.DOTALL)
    if m:
        inner = m.group(1).strip()
        m2 = re.search(r"```(?:tsx|typescript|ts|jsx)?\s*\n(.*?)```", inner, re.DOTALL)
        return m2.group(1).strip() if m2 else inner
    m3 = re.search(r"```(?:tsx|typescript|ts|jsx)?\s*\n(.*?)```", text, re.DOTALL)
    if m3:
        return m3.group(1).strip()
    text = re.sub(r"^<code>\s*", "", text)
    text = re.sub(r"^```(?:tsx|typescript|ts|jsx)?\s*\n", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    text = re.sub(r"\s*</code>$", "", text)
    return text.strip()


def _autofix_static_file(code: str) -> str:
    """确定性自动修复：把裸 src="assets/xxx.png" 自动包上 staticFile('assets/xxx.png')，避免 404。"""
    pattern = re.compile(r'src=(["\'])(/?assets/[^"\']+)\1')
    if not pattern.search(code):
        return code

    fixed = pattern.sub(lambda m: f"src={{staticFile('{m.group(2).lstrip('/')}')}}", code)
    # Ensure staticFile is imported from 'remotion'
    if "staticFile" not in code:
        remotion_import = re.search(r"import\s*\{([^}]+)\}\s*from\s*['\"]remotion['\"]", fixed)
        if remotion_import:
            old_clause = remotion_import.group(0)
            new_clause = old_clause.replace("{", "{ staticFile, ", 1)
            fixed = fixed.replace(old_clause, new_clause, 1)
        else:
            fixed = "import { staticFile } from 'remotion';\n" + fixed
    return fixed


# 只收提示词里明令禁止、且命中即确定违规的写法（逐帧渲染下它们要么无效要么导致闪烁）
_FORBIDDEN_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"@keyframes"), "Forbidden CSS `@keyframes`. Drive all animations deterministically with `useCurrentFrame()`."),
    (re.compile(r"Math\.random\("), "Forbidden `Math.random()`. Use deterministic math functions."),
    (
        re.compile(r"\b(?:setTimeout|setInterval|requestAnimationFrame)\s*\("),
        "Forbidden timers (`setTimeout` / `setInterval` / `requestAnimationFrame`). Derive everything from `useCurrentFrame()`.",
    ),
    (re.compile(r"\bDate\.now\(|\bnew Date\("), "Forbidden wall-clock time (`Date`). Derive everything from `useCurrentFrame()`."),
    (
        re.compile(r"""\btransition\s*:\s*(['"`])[^'"`]*\d(?:ms|s)\b"""),
        "Forbidden CSS `transition`. Interpolate the value per frame with `interpolate()` / `spring()` instead.",
    ),
]


def _lint_common(code: str) -> list[str]:
    """SharedAssets 与 Segment 共用的硬性违规检查。"""
    issues = [msg for pattern, msg in _FORBIDDEN_PATTERNS if pattern.search(code)]
    non_svg_urls = [
        u for u in re.findall(r"https?://[^\s'\"`)]+", code) if "w3.org/" not in u
    ]
    if non_svg_urls:
        issues.append(f"Forbidden external URL detected: {non_svg_urls[:2]}")
    return issues


def _run_tsc_check(files: list[Path]) -> tuple[bool, str | None]:
    """极速 TypeScript 严格校验（~1.5s），无需启动浏览器。"""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", dir=str(ROOT_DIR), delete=False, encoding="utf-8"
    ) as tf:
        cfg_path = Path(tf.name)
        json.dump(
            {
                "compilerOptions": {
                    "target": "ES2022",
                    "module": "ESNext",
                    "moduleResolution": "bundler",
                    "jsx": "react-jsx",
                    "strict": True,
                    "noEmit": True,
                    "skipLibCheck": True,
                    "esModuleInterop": True,
                    "lib": ["ES2022", "DOM", "DOM.Iterable"],
                },
                "files": [str(f.resolve()) for f in files],
            },
            tf,
        )
    try:
        proc = subprocess.run(
            [str(TSC_BIN), "-p", str(cfg_path)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode == 0:
            return True, None
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return False, out[:2500]
    except subprocess.TimeoutExpired:
        # 多段并行时机器繁忙可能超时：按未通过处理，不让整条流水线崩掉
        return False, "tsc timed out after 180s"
    finally:
        cfg_path.unlink(missing_ok=True)


SHARED_COMPONENT_SYSTEM_PROMPT = """You are a Remotion UI component engineer. From `theme.ts` and one component spec, write **one** reusable React component file.

Hard requirements:
1. The file starts with exactly these two imports and no others: `import React from 'react';` and `import { THEME } from './theme';`. Do not import from 'remotion' or anywhere else.
2. Export one named component using the spec's `component_name`: `export const Name: React.FC<Props> = (props) => { ... }`, and write out `type Props = { ... }`.
3. The component is purely presentational: its look is fully determined by its props. Do not call `useCurrentFrame`, `interpolate` or `spring`; no timers, CSS animations or `Math.random()`. When it needs to animate, take a numeric prop (for example `progress?: number`, 0 to 1) that the caller passes in.
4. Props always include an optional `style?: React.CSSProperties`, merged onto the outermost element so the caller can position it.
5. Colours and fonts come only from `THEME.palette` and `THEME.fonts`; all styling is inline `style` objects.
6. When components already written are shown, this one must fit them: if it is drawn over or next to one of them (an outline over a shape, a label on a panel), use the same `viewBox`, the same coordinates and the same proportions so the two line up exactly.
7. Length: 40-90 lines. Output the complete TSX file inside `<code>...</code>` and nothing else.
"""


def shared_component_file(name: str) -> str:
    return f"Shared_{name}.tsx"


def read_shared_code(src_dir: Path) -> str:
    """给镜头 Coder 看的共享组件源码：SharedAssets.tsx 只是转出口，这里把各组件文件拼起来。"""
    files = sorted(src_dir.glob("Shared_*.tsx"))
    if not files:
        index = src_dir / "SharedAssets.tsx"
        return index.read_text(encoding="utf-8") if index.exists() else ""
    return "\n\n".join(f"// ---- {f.name} ----\n{f.read_text(encoding='utf-8')}" for f in files)


def _shared_component_issues(code: str, name: str) -> list[str]:
    issues = _lint_common(code)
    if not re.search(rf"export\s+(?:const|function)\s+{re.escape(name)}\b", code):
        issues.append(f"Missing required named export `{name}`.")
    for mod in re.findall(r"from\s+['\"]([^'\"]+)['\"]", code):
        if mod not in ("react", "./theme"):
            issues.append(f"Import from '{mod}' is not allowed here; only 'react' and './theme'.")
    return issues


def _build_shared_component(
    comp: dict[str, Any], *, theme_path: Path, src_dir: Path, model: str, max_attempts: int, reuse_existing: bool,
    earlier: list[Path] | None = None,
) -> bool:
    name = str(comp.get("component_name", ""))
    out_path = src_dir / shared_component_file(name)
    if reuse_existing and out_path.exists():
        code = out_path.read_text(encoding="utf-8")
        if not _shared_component_issues(code, name) and _run_tsc_check([theme_path, out_path])[0]:
            print(f"  [SharedAssets/{name}] 沿用已有文件", flush=True)
            return True
    done = "".join(f"// {f.name}\n{f.read_text(encoding='utf-8')}\n" for f in earlier or [])
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SHARED_COMPONENT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"[theme.ts]\n```ts\n{theme_path.read_text(encoding='utf-8')}\n```\n\n"
                + (f"[Components already written for this video]\n```tsx\n{done}```\n\n" if done else "")
                + f"[Component spec]\n```json\n{json.dumps(comp, ensure_ascii=False, indent=2)}\n```\n\n"
                f"Output the complete code of `{out_path.name}` inside `<code>...</code>`."
            ),
        },
    ]
    for attempt in range(1, max_attempts + 1):
        raw, truncated = chat_completion_ex(messages, model=model, temperature=0.25, max_tokens=4096, tag="coder_shared_assets", meta={"component": name})
        code = _autofix_static_file(_extract_code(raw))
        out_path.write_text(code, encoding="utf-8")
        issues = ["Output was cut off; write a shorter component."] if truncated else _shared_component_issues(code, name)
        feedback = "Static checks failed. Fix these and output the complete file:\n" + "\n".join(f"- {x}" for x in issues) if issues else ""
        if not issues:
            ok, err = _run_tsc_check([theme_path, out_path])
            if ok:
                print(f"  [SharedAssets/{name}] 第 {attempt} 次 -> PASS ({code.count(chr(10)) + 1} 行)", flush=True)
                return True
            feedback = f"TypeScript compile errors. Fix them and output the complete file:\n{(err or '')[:2000]}"
        print(f"  [SharedAssets/{name}] 第 {attempt} 次 -> FAIL", flush=True)
        # 只保留最近一次失败，避免上下文随重试变长
        del messages[2:]
        messages.append({"role": "assistant", "content": f"<code>\n{code}\n</code>"})
        messages.append({"role": "user", "content": feedback})
    out_path.unlink(missing_ok=True)
    return False


def generate_shared_assets(
    plan: dict[str, Any],
    *,
    theme_path: Path,
    out_path: Path,
    model: str = "MiniMax-M4",
    max_attempts: int = 2,
    reuse_existing: bool = False,
) -> str:
    """逐个生成共享组件（每个组件一个文件、单独过 Lint + tsc），SharedAssets.tsx 只做转出口。

    一次只写一个 40～90 行的组件，小模型也放得下；某个组件几次都没过就放弃它——
    镜头代码可以自己画，不值得让整条任务失败。
    """
    reusable = (plan.get("shared_assets") or {}).get("reusable_components") or []
    src_dir = out_path.parent
    wanted = {shared_component_file(str(c.get("component_name", ""))) for c in reusable}
    for stale in src_dir.glob("Shared_*.tsx"):
        if stale.name not in wanted:
            stale.unlink()
    passed: list[str] = []
    for comp in reusable:
        name = str(comp.get("component_name", ""))
        if not re.fullmatch(r"[A-Z][A-Za-z0-9]*", name):
            continue
        if _build_shared_component(comp, theme_path=theme_path, src_dir=src_dir, model=model,
                                   max_attempts=max_attempts, reuse_existing=reuse_existing,
                                   earlier=[src_dir / shared_component_file(n) for n in passed]):
            passed.append(name)
        else:
            print(f"  [SharedAssets/{name}] 放弃：镜头代码将自行绘制该元素", flush=True)
    index = "".join(f"export * from './Shared_{n}';\n" for n in passed) or "export {};\n"
    out_path.write_text(index, encoding="utf-8")
    return read_shared_code(src_dir)


