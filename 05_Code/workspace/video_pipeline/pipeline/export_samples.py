"""入选判定 + 训练样本导出。只读已有产物，不调用模型、不渲染。

    # 只看判定（逐条打印，并写 quality_gate.json）
    python3 -m pipeline.export_samples <project_dir 或 batch_dir> [...]
    # 判定并导出样本
    python3 -m pipeline.export_samples <project_dir 或 batch_dir> [...] --out <dir> [--include-review]

【入选判定】只用确定性信号（渲染是否成功、画面量测、要求文字核对、看帧修复的结局），分三档：
- accept：没有硬缺陷，软信号也都正常；
- review：没有硬缺陷，但有软信号，需要人看一眼再决定；
- reject：有硬缺陷。
规则是初值，尚未在足够多的成片上与人工判断对照过。量测查不出构图和美观问题，
accept 只表示“没有量得出的缺陷”，不等于画面好看。

【样本导出】来源是每个项目的 llm_calls/calls.jsonl（每次模型调用的完整输入输出）。
默认只导出 accept 的成片 / 镜头；加 --include-review 时也导出 review 档（样本里带着档位）。
每行一个样本：{id, task_id, role, messages, target, quality}。
- planner.jsonl          用户需求 → 通过校验的整份规划
- coder_draft.jsonl      镜头任务 → 最终留用的镜头代码（修编译和看帧修复之后的版本，不含流水线提供的文件头）
- coder_repair.jsonl     带行号的文件 + 编译报错 → 让编译通过的局部修改
- coder_judge.jsonl      规格 + 画面 + 量测 → 审片结论
- coder_fix.jsonl        带行号的文件 + 问题清单 → 被采纳的局部修改
messages 里的图片是 {"type": "image_file", "file": "<导出目录下的相对路径>"}。
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from .shot_coder import strip_header

# 硬缺陷：出现一条就 reject
HARD_CODES = {
    "text_overlap", "text_clipped", "text_ghost_at_shot_change", "empty_frame", "probe_failed",
    "required_text_missing", "required_text_faint",
}
# 软信号：出现就降为 review
SOFT_CODES = {"text_too_small", "content_sparse", "required_text_too_brief", "required_text_too_small"}
DURATION_TOLERANCE = 0.10      # 成片时长偏离任务要求超过这个比例 → review
MIN_REVIEW_OK_RATIO = 0.6      # 以“没问题”结束看帧修复的镜头比例低于它 → review


def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _worst(a: str, b: str) -> str:
    order = ["accept", "review", "reject"]
    return order[max(order.index(a), order.index(b))]


def gate_project(project_dir: Path, target_s: float | None = None) -> dict[str, Any]:
    """返回 {verdict, reasons, shots: {shot_id: {verdict, reasons, reviewOutcome}}}，并写到 quality_gate.json。"""
    summary = _load(project_dir / "run_summary.json")
    layout = _load(project_dir / "out" / "layout_report.json")
    reports = _load(project_dir / "coder_report.json") or []
    if not summary or not (project_dir / "out" / "final.mp4").exists():
        result = {"verdict": "reject", "reasons": ["没有完成渲染（缺 run_summary.json 或 final.mp4）"], "shots": {}}
        return result
    if not layout:
        result = {"verdict": "review", "reasons": ["没有排版量测数据，无法自动判定"], "shots": {}}
        return result

    shots: dict[str, dict[str, Any]] = {}
    for rep in reports:
        for sh in rep.get("shots") or []:
            outcome = (sh.get("review") or {}).get("outcome")
            entry = {"verdict": "accept", "reasons": [], "reviewOutcome": outcome}
            if not sh.get("passed"):
                entry["verdict"] = "reject"
                entry["reasons"].append("代码没有通过编译")
            elif outcome not in ("ok", "edited"):
                entry["verdict"] = "review"
                entry["reasons"].append(f"看帧修复没有以“没问题”结束（{outcome}）")
            shots[str(sh.get("shot_id"))] = entry

    def note(shot_id: str, code: str, detail: str) -> None:
        entry = shots.setdefault(str(shot_id), {"verdict": "accept", "reasons": [], "reviewOutcome": None})
        level = "reject" if code in HARD_CODES else "review" if code in SOFT_CODES else "accept"
        entry["verdict"] = _worst(entry["verdict"], level)
        entry["reasons"].append(f"[{code}] {detail}")

    for frame in layout.get("frames") or []:
        for issue in frame.get("issues") or []:
            note(frame.get("shot_id"), issue["code"], f"第 {frame['frame']} 帧 {issue['detail']}")
    for audit in layout.get("textAudit") or []:
        if audit.get("issue"):
            note(audit["shot_id"], audit["issue"]["code"], audit["issue"]["detail"])

    verdict, reasons = "accept", []
    n_reject = sum(1 for s in shots.values() if s["verdict"] == "reject")
    if n_reject:
        verdict = "reject"
        reasons.append(f"{n_reject} 个镜头有硬缺陷")
    soft = sum(1 for s in shots.values() for r in s["reasons"] if any(f"[{c}]" in r for c in SOFT_CODES))
    if soft:
        verdict = _worst(verdict, "review")
        reasons.append(f"{soft} 条软信号（字小 / 画面空 / 文字停留短）")
    reviewed = [s for s in shots.values() if s["reviewOutcome"]]
    if reviewed:
        ok_ratio = sum(1 for s in reviewed if s["reviewOutcome"] == "ok") / len(reviewed)
        if ok_ratio < MIN_REVIEW_OK_RATIO:
            verdict = _worst(verdict, "review")
            reasons.append(f"只有 {ok_ratio:.0%} 的镜头以“没问题”结束看帧修复")
    if summary.get("segmentsRenderRepaired"):
        verdict = _worst(verdict, "review")
        reasons.append("整片渲染时抛过异常并回修过")
    if not layout.get("textAudit") and any(sh.get("required_texts") for sh in _plan_shots(project_dir)):
        verdict = _worst(verdict, "review")
        reasons.append("没有按渲染结果核对过要求文字（旧版运行，需先重跑 --check-only）")
    actual = summary.get("durationS")
    if target_s and actual and abs(actual - target_s) > DURATION_TOLERANCE * target_s:
        verdict = _worst(verdict, "review")
        reasons.append(f"成片 {actual}s，任务要求 {target_s}s")

    result = {
        "verdict": verdict, "reasons": reasons, "shots": shots,
        "shotCounts": {v: sum(1 for s in shots.values() if s["verdict"] == v) for v in ("accept", "review", "reject")},
    }
    (project_dir / "quality_gate.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def _plan_shots(project_dir: Path) -> list[dict[str, Any]]:
    plan = _load(project_dir / "video_plan_v1.json") or {}
    return [sh for seg in plan.get("segments") or [] for sh in seg.get("shots") or []]


def projects_in(path: Path) -> list[tuple[Path, float | None]]:
    """给的是批次目录时展开成各任务目录（并带上任务要求的时长），否则就是它自己。"""
    manifest = path / "manifest.jsonl"
    if not manifest.exists():
        return [(path, None)]
    out = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            task = json.loads(line)
            canvas = task.get("canvas") or {}
            target = canvas["durationInFrames"] / canvas["fps"] if canvas.get("durationInFrames") and canvas.get("fps") else None
            out.append((path / task["task_id"], target))
    return out


ROLES = ("planner", "coder_draft", "coder_repair", "coder_judge", "coder_fix")


def _calls(project: Path) -> list[dict[str, Any]]:
    path = project / "llm_calls" / "calls.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _body(code: str) -> str:
    """去掉流水线提供的文件头，只留模型该写的部分。"""
    return strip_header(code).lstrip("\n")


def _copy_images(messages: list[dict[str, Any]], project: Path, out_dir: Path, task_id: str) -> list[dict[str, Any]]:
    result = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "image_file":
                    src = project / "llm_calls" / part["file"]
                    rel = Path("images") / task_id / Path(part["file"]).name
                    (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                    if src.exists() and not (out_dir / rel).exists():
                        shutil.copyfile(src, out_dir / rel)
                    parts.append({"type": "image_file", "file": str(rel)})
                else:
                    parts.append(part)
            result.append({**msg, "content": parts})
        else:
            result.append(msg)
    return result


def export_project(project: Path, target_s: float | None, out_dir: Path, allowed: set[str]) -> dict[str, list[dict[str, Any]]]:
    samples: dict[str, list[dict[str, Any]]] = {r: [] for r in ROLES}
    calls = _calls(project)
    if not calls:
        return samples
    gate = gate_project(project, target_s)
    task_id = project.name
    video_ok = gate["verdict"] in allowed

    def add(role: str, key: str, messages: list[dict[str, Any]], target: str, quality: dict[str, Any]) -> None:
        samples[role].append({
            "id": f"{task_id}/{role}/{key}", "task_id": task_id, "role": role,
            "messages": _copy_images(messages, project, out_dir, task_id), "target": target,
            "quality": {"video": gate["verdict"], **quality},
        })

    # ---- 规划：整片入选才用。每一步取最后一次调用（就是通过校验的那次），输入只留最初的两条消息 ----
    if video_ok:
        last: dict[tuple[str, str], dict[str, Any]] = {}
        for c in calls:
            if c["tag"] == "planner":
                last[(c["tag"], str(c["meta"].get("step")))] = c
        for (tag, step), c in last.items():
            add(tag, step.replace(" ", "_"), c["messages"][:2], c["reply"], {"attempts": c["meta"].get("attempt")})

    # ---- 写代码：按镜头入选 ----
    records = {}
    for rec_path in (project / "trajectory").glob("Shot_*/record.json"):
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        records[str(rec["shot_id"])] = rec
    for shot_id, rec in records.items():
        shot_gate = gate["shots"].get(shot_id, {"verdict": "review"})
        quality = {"shot": shot_gate["verdict"], "reviewOutcome": (rec.get("review") or {}).get("outcome")}
        shot_calls = [c for c in calls if str(c["meta"].get("shot_id")) == shot_id]
        final_path = Path(rec["file"]) if Path(rec["file"]).exists() else project / "src" / f"{rec['component_name']}.tsx"
        ok_attempts = {h["attempt"] for h in rec.get("history") or [] if h.get("ok")}
        review_hist = {h["round"]: h for h in (rec.get("review") or {}).get("history") or []}

        if shot_gate["verdict"] in allowed and rec.get("passed") and final_path.exists():
            first = next((c for c in shot_calls if c["tag"] == "coder_shot_draft"), None)
            if first:
                target = "<code>\n" + _body(final_path.read_text(encoding="utf-8")).rstrip() + "\n</code>"
                add("coder_draft", shot_id, first["messages"][:2], target,
                    {**quality, "attempts": rec.get("attempts"), "lines": rec.get("lines")})
        for c in shot_calls:
            meta = c["meta"]
            if c["tag"] == "coder_shot_repair" and meta.get("attempt") in ok_attempts:
                add("coder_repair", f"{shot_id}/attempt_{meta['attempt']}", c["messages"], c["reply"], quality)
            elif c["tag"] == "coder_shot_judge":
                add("coder_judge", f"{shot_id}/round_{meta.get('round')}", c["messages"], c["reply"], quality)
            elif c["tag"] == "coder_shot_review":
                hist = review_hist.get(meta.get("round")) or {}
                nxt = review_hist.get((meta.get("round") or 0) + 1) or {}
                applied = str(hist.get("action", "")).endswith("edit(s)") or hist.get("action") == "full_file"
                kept = not str(nxt.get("action", "")).startswith("reverted")
                # 同一轮可能问了两次，只有最后一次的修改被应用
                is_last = c is [x for x in shot_calls if x["tag"] == "coder_shot_review" and x["meta"].get("round") == meta.get("round")][-1]
                if applied and kept and is_last:
                    add("coder_fix", f"{shot_id}/round_{meta.get('round')}", c["messages"], c["reply"], quality)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate finished runs and export training samples")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--out", default="", help="导出目录；不给就只做入选判定")
    parser.add_argument("--include-review", action="store_true", help="也导出判定为 review 的成片 / 镜头")
    args = parser.parse_args()
    projects = [pt for arg in args.paths for pt in projects_in(Path(arg))]
    for project, target in projects:
        res = gate_project(project, target)
        counts = res.get("shotCounts") or {}
        print(f"{project.name}: {res['verdict']}  镜头 accept/review/reject = "
              f"{counts.get('accept', 0)}/{counts.get('review', 0)}/{counts.get('reject', 0)}")
        for r in res["reasons"]:
            print(f"    - {r}")
        for sid, s in res["shots"].items():
            if s["verdict"] != "accept":
                print(f"    {sid} [{s['verdict']}] " + "；".join(s["reasons"])[:200])
    if not args.out:
        return
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    allowed = {"accept", "review"} if args.include_review else {"accept"}
    merged: dict[str, list[dict[str, Any]]] = {r: [] for r in ROLES}
    for project, target in projects:
        for role, items in export_project(project, target, out_dir, allowed).items():
            merged[role].extend(items)
    print(f"\n导出到 {out_dir}：")
    for role, items in merged.items():
        with (out_dir / f"{role}.jsonl").open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"  {role}: {len(items)}")


if __name__ == "__main__":
    main()
