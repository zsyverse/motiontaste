"""画面排版规则检查：对试渲染帧做判定，只记警告、不打回 Coder。

两类数据：
- renderer/template/LayoutProbe.tsx 在浏览器里量到的文字块（位置、不透明度、字号、被裁比例），
  原始数据存 out/layout_probe.json；
- 试渲染静帧 out/smoke/frame_*.jpeg 的边缘强度，用来估计画面里有多少地方真的画了东西。
  （按盒子包围盒算会把一个大空面板算成“满”，所以改看像素。）

判定都在这里，调阈值后可以直接对旧数据重算，不必重新渲染：

    python3 -m pipeline.layout_check <project_dir>

阈值是初值，只在少量成片上对过，需要在更多成片上对照人工判断后再校准。
"""

import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter

from .compiler_v1 import min_text_px

THRESHOLDS: dict[str, float] = {
    "visible_opacity": 0.5,        # 稳定帧上不透明度达到这个值的文字才算“在屏上”
    "ghost_opacity": 0.2,          # 换镜帧上达到这个值就算还看得见（用来查重影）
    "overlap_ratio": 0.3,          # 两个文字块的交叠面积 / 较小者面积
    "ghost_min_samples": 2,        # 换镜后连续几个采样帧都交叠才算重影（单帧交叠是正常的交叉淡入）
    "clipped_visible_ratio": 0.6,  # 文字可见部分低于这个比例算被裁切或出画（带透视/缩放的容器会量出 0.7 左右的假裁切）
    "min_font_px": 16.0,           # 低于这个字号在 1080p 成片里基本读不清
    "ink_edge_level": 4.0,         # 一个网格的平均边缘强度达到它算“画了东西”（空背景实测不超过 1）
    "sparse_ink_ratio": 0.2,       # 画了东西的网格比例低于它算画面太空
    "text_seen_opacity": 0.2,      # 要求文字达到这个不透明度才算“出现过”
    "text_readable_opacity": 0.8,  # 要求文字达到这个不透明度、且基本没被裁才算“读得清”
    "text_readable_visible": 0.9,
    "read_time_slack": 0.75,       # 读得清的时长低于 min_read_s 的这个比例才报（采样有间隔，留余量）
    "audit_min_samples": 4,        # 一个镜头里采样帧少于这个数时不判断停留时长
}


INK_COLS, INK_ROWS = 24, 13


def ink_grid(still_path: Path) -> list[str] | None:
    """把静帧分成 24x13 的网格，返回每格是否有可见内容（'1'/'0'）。读不到图返回 None。"""
    try:
        with Image.open(still_path) as img:
            gray = img.convert("L")
    except OSError:
        return None
    w, h = gray.size
    hud = max(1, round(h * 0.015))  # 顶部进度条不算内容
    edges = gray.crop((0, hud, w, h)).filter(ImageFilter.FIND_EDGES)
    edges = edges.crop((2, 2, edges.width - 2, edges.height - 2))
    small = edges.resize((INK_COLS, INK_ROWS), Image.BOX)
    level = THRESHOLDS["ink_edge_level"]
    return [
        "".join("1" if small.getpixel((c, r)) >= level else "0" for c in range(INK_COLS))
        for r in range(INK_ROWS)
    ]


def _area(t: dict[str, Any]) -> float:
    return max(0.0, float(t["w"])) * max(0.0, float(t["h"]))


def _overlap_ratio(a: dict[str, Any], b: dict[str, Any]) -> float:
    w = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
    h = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
    smaller = min(_area(a), _area(b))
    return (w * h) / smaller if w > 0 and h > 0 and smaller > 0 else 0.0


def _glyph_band(t: dict[str, Any]) -> dict[str, Any]:
    """量到的是行框（含行距）；单行文字把高度收到字形带（约 1 个字号）再判交叠，
    否则行距小于默认值的紧凑多行标题（如上下两行的大标题）会被误报为互相压住。"""
    fp = float(t.get("fontPx") or 0)
    if fp <= 0 or t["h"] <= fp * 1.05 or t["h"] > fp * 1.9:  # 已经很紧，或本身就是多行块：不动
        return t
    cy = t["y"] + t["h"] / 2
    return {**t, "y": cy - fp / 2, "h": fp}


def _overlaps(shown: list[dict[str, Any]], th: dict[str, float]) -> dict[str, list[str]]:
    """交叠的文字块，按较大的那块归并：{大块文案: [压在它上面的文案, ...]}。

    标题常被拆成逐字节点，归并后一处交叠只报一条。
    """
    found: dict[str, list[str]] = {}
    for i, a in enumerate(shown):
        for b in shown[i + 1 :]:
            if a["text"] == b["text"]:
                continue  # 同一文案叠两层通常是描边/发光效果
            if _overlap_ratio(_glyph_band(a), _glyph_band(b)) >= th["overlap_ratio"]:
                big, small = (a, b) if _area(a) >= _area(b) else (b, a)
                found.setdefault(big["text"], [])
                if small["text"] not in found[big["text"]]:
                    found[big["text"]].append(small["text"])
    return found


def _describe(big: str, smalls: list[str]) -> str:
    other = "".join(smalls) if all(len(x) == 1 for x in smalls) else '", "'.join(smalls[:4])
    return f'"{big}" overlaps "{other}"'


def analyze_frame(
    probe: dict[str, Any],
    info: dict[str, Any],
    ink: list[str] | None = None,
    th: dict[str, float] = THRESHOLDS,
) -> dict[str, Any]:
    """返回单帧的度量和警告。info 是该帧的 {frame, kind, segment_id, shot_id}。

    kind：stable 查排版；shot_change 只收集交叠（是否算重影由 analyze_layout 跨帧判断）；
    final 是全片最后一帧，常是收尾淡出，不做排版判定。
    """
    issues: list[dict[str, Any]] = []
    if not probe or probe.get("error"):
        return {**info, "metrics": {}, "ghosts": {}, "issues": [{"code": "probe_failed", "detail": str((probe or {}).get("error", "no data"))}]}

    kind = info["kind"]
    texts = probe.get("texts") or []
    min_op = th["visible_opacity"] if kind == "stable" else th["ghost_opacity"]
    shown = [t for t in texts if t["opacity"] >= min_op and t["visibleRatio"] > 0]
    metrics: dict[str, Any] = {"texts": len(shown)}
    if ink:
        metrics["inkRatio"] = round(sum(row.count("1") for row in ink) / (len(ink) * len(ink[0])), 3)
        metrics["inkRows"] = [row.count("1") for row in ink]

    if kind == "shot_change":
        return {**info, "metrics": metrics, "ghosts": _overlaps(shown, th), "issues": []}
    if kind != "stable":
        return {**info, "metrics": metrics, "ghosts": {}, "issues": []}

    # 1. 文字互相压住
    for big, smalls in _overlaps(shown, th).items():
        issues.append({"code": "text_overlap", "detail": _describe(big, smalls)})

    # 2. 文字被裁切或伸出画布
    for t in shown:
        if t["visibleRatio"] < th["clipped_visible_ratio"]:
            issues.append({"code": "text_clipped", "detail": f"\"{t['text']}\" is only {t['visibleRatio']:.0%} visible"})

    # 3. 字太小（汇总成一条）
    tiny = [t for t in shown if t["fontPx"] < th["min_font_px"] and len(t["text"]) >= 2]
    if tiny:
        smallest = min(t["fontPx"] for t in tiny)
        sample = '", "'.join(dict.fromkeys(t["text"] for t in tiny[:3]))
        issues.append(
            {"code": "text_too_small", "detail": f"{len(tiny)} text node(s) smaller than {th['min_font_px']:.0f}px (smallest {smallest}px), e.g. \"{sample}\""}
        )
    metrics["minFontPx"] = min((t["fontPx"] for t in shown), default=None)

    # 4. 画面空
    if "inkRatio" in metrics:
        if metrics["inkRatio"] == 0 and not shown:
            issues.append({"code": "empty_frame", "detail": "this frame has no foreground content at all"})
        elif metrics["inkRatio"] < th["sparse_ink_ratio"]:
            issues.append({"code": "content_sparse", "detail": f"only {metrics['inkRatio']:.0%} of the frame's grid cells contain content"})

    return {**info, "metrics": metrics, "ghosts": {}, "issues": issues}


def _squeeze(text: str) -> str:
    return "".join(str(text).split()).lower()


def _find_text(target: str, texts: list[dict[str, Any]], th: dict[str, float]) -> dict[str, float] | None:
    """在一帧的文字节点里找 target（忽略空白和大小写；允许被拆成相邻的多个节点）。

    返回 {opacity, visible, blur}（拆开时取各节点里最差的值）；找不到返回 None。
    同一文案出现多处时取最清楚的一处。
    """
    want = _squeeze(target)
    if not want:
        return None
    nodes = [(t, _squeeze(t["text"])) for t in texts if t["opacity"] >= th["text_seen_opacity"]]
    best: dict[str, float] | None = None

    def offer(group: list[dict[str, Any]]) -> None:
        nonlocal best
        cand = {
            "opacity": min(t["opacity"] for t in group),
            "visible": min(t["visibleRatio"] for t in group),
            "blur": max(t.get("blur", 0) for t in group),
            "fontPx": min(t["fontPx"] for t in group),
        }
        if best is None or (cand["opacity"], cand["visible"]) > (best["opacity"], best["visible"]):
            best = cand

    for i, (t, sq) in enumerate(nodes):
        # 节点文字在探针里被截断时，按前缀比对
        cut = len(str(t["text"])) >= 40 and len(sq) < len(want) and want.startswith(sq)
        if want in sq or cut:
            offer([t])
            continue
        if not sq or sq not in want:
            continue
        acc, group = "", []
        for t2, sq2 in nodes[i:]:
            if not sq2 or sq2 not in want:
                break
            acc += sq2
            group.append(t2)
            if want in acc:
                offer(group)
                break
            if len(acc) > len(want) + 8 or not want.startswith(acc) and want.find(acc) < 0:
                break
    return best


def audit_required_texts(
    probe_data: dict[str, Any],
    frames: list[dict[str, Any]],
    shots: list[dict[str, Any]],
    fps: int,
    th: dict[str, float] = THRESHOLDS,
) -> list[dict[str, Any]]:
    """按渲染结果核对每个镜头的 required_texts：有没有上屏、够不够清楚、停留够不够读。

    用该镜头的全部采样帧（任何 kind）。返回每条文字一条记录：
    {segment_id, shot_id, text, samples, seen, maxOpacity, readableS, minReadS, issue}。
    readableS 是估计值：每个“读得清”的采样帧代表它到相邻采样帧各一半的时间。
    """
    by_shot: dict[str, list[dict[str, Any]]] = {}
    for f in frames:
        probe = probe_data.get(str(f["frame"])) or {}
        if probe and not probe.get("error"):
            by_shot.setdefault(str(f["shot_id"]), []).append(
                {**f, "texts": probe.get("texts") or [], "canvas": (probe.get("width"), probe.get("height"))})
    out: list[dict[str, Any]] = []
    for shot in shots:
        shot_id = str(shot.get("shot_id"))
        samples = sorted(by_shot.get(shot_id) or [], key=lambda f: f["frame"])
        if not samples:
            continue
        nums = [f["frame"] for f in samples]
        spans = []
        for i, n in enumerate(nums):
            dur = float(shot.get("duration_s") or 1.0) * fps
            left = (n - nums[i - 1]) / 2 if i > 0 else (nums[1] - n) / 2 if len(nums) > 1 else dur / 2
            right = (nums[i + 1] - n) / 2 if i + 1 < len(nums) else left
            spans.append((left + right) / fps)
        done: set[str] = set()
        for rt in shot.get("required_texts") or []:
            text = str(rt.get("text", "")).strip() if isinstance(rt, dict) else ""
            if not text or text in done:
                continue
            done.add(text)
            seen, readable_s, max_op, font_px = 0, 0.0, 0.0, 0.0
            for f, span in zip(samples, spans):
                hit = _find_text(text, f["texts"], th)
                if not hit:
                    continue
                seen += 1
                max_op = max(max_op, hit["opacity"])
                if hit["opacity"] >= th["text_readable_opacity"] and hit["visible"] >= th["text_readable_visible"] and not hit["blur"]:
                    readable_s += span
                    font_px = max(font_px, hit["fontPx"])
            min_read = float(rt.get("min_read_s") or 0)
            issue = None
            if not seen:
                issue = ("required_text_missing", f"required text \"{text}\" is not on screen in any of the {len(samples)} sampled frames of this shot")
            elif readable_s == 0:
                issue = ("required_text_faint", f"required text \"{text}\" is never clearly shown (highest opacity {max_op:.2f}, or it is clipped / blurred)")
            elif len(samples) >= th["audit_min_samples"] and min_read and readable_s < min_read * th["read_time_slack"]:
                issue = ("required_text_too_brief", f"required text \"{text}\" is clearly shown for about {readable_s:.1f}s, less than the {min_read:.1f}s the spec requires")
            cw, ch = samples[0]["canvas"]
            need_px = min_text_px(str(rt.get("role", "")), int(cw), int(ch)) if cw and ch else 0
            if issue is None and font_px and font_px < need_px * 0.9:
                issue = ("required_text_too_small", f"required text \"{text}\" is {font_px:.0f}px, below the readable minimum of {need_px}px (wrap it or enlarge its box instead of shrinking the font)")
            out.append({
                "fontPx": font_px or None,
                "segment_id": samples[0]["segment_id"], "shot_id": shot_id, "text": text, "samples": len(samples),
                "seen": seen, "maxOpacity": round(max_op, 2), "readableS": round(readable_s, 2), "minReadS": min_read,
                "issue": {"code": issue[0], "detail": issue[1]} if issue else None,
            })
    return out


def analyze_layout(
    probe_data: dict[str, Any],
    frames: list[dict[str, Any]],
    smoke_dir: Path | None = None,
    shots: list[dict[str, Any]] | None = None,
    fps: int = 30,
) -> dict[str, Any]:
    """汇总所有试渲染帧。返回 {counts, warnings: [一行一条], frames: [...], textAudit: [...]}。

    给了 shots（规格里的镜头列表）时，同时按渲染结果核对 required_texts。
    kind 为 audit 的帧只用来核对文字，不做排版判定。
    """
    results = []
    for f in frames:
        ink = ink_grid(smoke_dir / f"frame_{f['frame']:05d}.jpeg") if smoke_dir and f["kind"] != "audit" else None
        results.append(analyze_frame(probe_data.get(str(f["frame"])) or {}, f, ink))

    # 重影：同一次换镜的几个采样帧里，同一块文字连续被压住才算（单帧是正常的交叉淡入）
    need = int(THRESHOLDS["ghost_min_samples"])
    by_shot: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in results:
        if r["kind"] == "shot_change":
            by_shot.setdefault((r["segment_id"], r["shot_id"]), []).append(r)
    for samples in by_shot.values():
        samples.sort(key=lambda r: r["frame"])
        for idx in range(len(samples) - need + 1):
            window = samples[idx : idx + need]
            for big in set.intersection(*(set(r["ghosts"]) for r in window)):
                last = window[-1]
                if not any(i["code"] == "text_ghost_at_shot_change" and big in i["detail"] for r in samples for i in r["issues"]):
                    last["issues"].append(
                        {
                            "code": "text_ghost_at_shot_change",
                            "detail": _describe(big, last["ghosts"][big]) + f", from frame {window[0]['frame']} until after frame {last['frame']}",
                        }
                    )

    warnings = [
        f"{r['segment_id']}/{r['shot_id']} frame {r['frame']} [{i['code']}] {i['detail']}"
        for r in results
        for i in r["issues"]
    ]
    counts: dict[str, int] = {}
    for r in results:
        for i in r["issues"]:
            counts[i["code"]] = counts.get(i["code"], 0) + 1
    audit = audit_required_texts(probe_data, frames, shots, fps) if shots else []
    for a in audit:
        if a["issue"]:
            warnings.append(f"{a['segment_id']}/{a['shot_id']} [{a['issue']['code']}] {a['issue']['detail']}")
            counts[a["issue"]["code"]] = counts.get(a["issue"]["code"], 0) + 1
    return {"thresholds": THRESHOLDS, "counts": counts, "warnings": warnings, "frames": results, "textAudit": audit}


AUDIT_STEP_S = 0.5        # 核对文字用的采样间隔
AUDIT_MAX_PER_SHOT = 10   # 每个镜头最多加多少个核对帧（长镜头自动拉大间隔）


def audit_offsets(n_frames: int, fps: int) -> list[int]:
    """一个镜头里用来核对文字的采样帧（镜头内帧号），均匀分布、含接近结尾的一帧。"""
    if n_frames <= 2:
        return []
    count = min(AUDIT_MAX_PER_SHOT, max(2, int(n_frames / fps / AUDIT_STEP_S)))
    return sorted({min(n_frames - 1, int(round((i + 0.5) * n_frames / count))) for i in range(count)})


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 -m pipeline.layout_check <project_dir>")
    project = Path(sys.argv[1])
    out_dir = project / "out"
    probe = json.loads((out_dir / "layout_probe.json").read_text(encoding="utf-8"))
    frames = json.loads((out_dir / "layout_report.json").read_text(encoding="utf-8"))["frames"]
    infos = [{k: f[k] for k in ("frame", "kind", "segment_id", "shot_id")} for f in frames]
    plan = json.loads((project / "video_plan_v1.json").read_text(encoding="utf-8"))
    shots = [sh for seg in plan["segments"] for sh in seg["shots"]]
    report = analyze_layout(probe, infos, out_dir / "smoke", shots, int(plan["meta_canvas"].get("fps", 30)))
    (out_dir / "layout_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["counts"], ensure_ascii=False))
    print("\n".join(report["warnings"]))


if __name__ == "__main__":
    main()
