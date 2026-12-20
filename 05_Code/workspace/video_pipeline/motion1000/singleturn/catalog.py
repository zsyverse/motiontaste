"""Build a fully offline training-data browser. Never run generated JavaScript or TSX."""

import argparse
import html
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from posttraining.files import require

from ..view1k.pack import read, rows, sha
from .motion_audit import recover
from .prompts import CODE, PLAN
from .single_response import content_hash

WEB = Path(__file__).resolve().parent / "web"
FEATURED = [
    ("d-pair-1", "pp-v155-C111", "任务看板", "卡片逐个出现，进度从 62% 升至 94%。", 0.73),
    ("coords-01", "pp-v110-0947", "链表插入", "先断开 A 到 C 的连接，再画出 A → B → C。", 0.93),
    ("margins-02", "pp-v10-0025", "节日贺卡", "标题擦入，礼物、角色与落款分行显示。", 0.77),
    ("scenes-01", "pp-v120-1389r", "灯芯点亮", "玻璃外壳随灯芯的光线亮起。", 0.82),
    ("coords-01", "pp-v16-0009", "交互演示", "点击按钮后，页面展开地址栏。", 0.87),
]
TITLES = {
    "plan": "写计划",
    "scene": "按计划写场景",
    "direct": "一次写齐",
    "agent": "完整轨迹",
    "repair": "纠错前缀",
}


def script(path, name, data):
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    raw = raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    raw = raw.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    path.write_text(f"const {name}={raw};\n")


def thumbnails(video, target, fraction, frames, width=915):
    require(target.suffix == ".jpg" and video.is_file(), "Invalid preview")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-y",
            "-ss",
            str(round((frames - 1) * fraction) / 30),
            "-threads",
            "1",
            "-i",
            str(video),
            "-filter_threads",
            "1",
            "-vf",
            f"scale={width}:-2",
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(target),
        ],
        check=True,
        timeout=60,
    )
    require(target.stat().st_size > 0, "Poster unavailable")


def card_posters(root, lookup):
    """A still of the selected single-turn movie, even with local preloading disabled."""
    dest = root / "assets" / "posters"
    dest.mkdir(exist_ok=True)

    def extract(item):
        key, mode, link, frames = item
        target = dest / f"{key}-{mode}.jpg"
        stage = dest / f".{key}-{mode}.tmp.jpg"
        thumbnails(root / link, stage, 0.72, frames, 416)
        stage.replace(target)

    items = [(key, mode, link, row[6]) for key, row in lookup.items() for mode, link in row[12].items()]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(extract, items))


def movie_index(root):
    base = root.parent / "view1k_20261220"
    universe = {}

    def add(tid, meta, rel):
        require(tid not in universe and re.fullmatch("[A-Za-z0-9_-]+", tid), "Repeated video ID")
        path = root / rel
        require(path.is_file() and sha(path) == meta["preview_sha256"], "Changed browsing video " + tid)
        universe[tid] = (rel, meta["frames"], meta["master_sha256"])

    for receipt in sorted((base / "receipts").glob("previews-*.json")):
        for r in read(receipt):
            add(r["task"], r, f"../view1k_20261220/gallery/{r['ordinal']:04d}/preview.mp4")
    require(len(universe) == 1500, "Missing old previews")
    for path in sorted((root / "gallery").glob("*/index.json")):
        require(re.fullmatch(r"[a-z0-9-]+", path.parent.name), "Unsafe preview name")
        for tid, meta in read(path).items():
            add(tid, meta, f"gallery/{path.parent.name}/{tid}.mp4")
    return universe


def index_row(c, i):
    return [
        i,
        c["length"],
        c["targets"],
        c["cot"],
        max(b - a for a, b, _ in c["spans"]),
        c["supervised"],
    ]


def actions(lines):
    out = []
    for t in lines:
        why = t["ignore"]
        label = "仅上下文" if why else f"{t['targets']:,}"
        tag = why or t["verdict"]
        out.append(
            f"<tr><td>{t['step']}</td><td><code>{html.escape(t['kind'])}</code></td><td>{html.escape(t['verdict'])}</td><td>{label}</td><td>{html.escape(str(tag)) if why else format(t['cot'], ',')}</td></tr>"
        )
    return "".join(out)


def source_pages(root, folder, r, ep, p, link):
    tid = r["task"]
    files = recover(ep)
    require(content_hash(files[CODE[1]]) == r["agent_code_sha256"], "Wrong source file")
    modes = " · ".join(TITLES[m] for m in ["plan", "scene", "direct"] if m in r["single"])
    state = "训练" if r["split"] == "train" else "验证"
    code = ""
    for name in (PLAN, *CODE):
        if name in files:
            content = files[name]
            code += f'<details><summary>{name}</summary><pre tabindex="0">{html.escape(content, quote=False)}</pre></details>'
    images = "".join(
        f'<a href="../{folder}/agent/images/{name}"><img src="../{folder}/agent/images/{name}" alt="工具观察 {i + 1}" loading="lazy"></a>'
        for i, name in enumerate(ep["images"])
    )
    supplemental = []
    for mode, items in r["single"].items():
        if items["movie"]:
            ref = f"../results/{items['source']}/{tid}"
            require(
                sha(root / ref[3:] / "out/final.mp4") == items["movie"], "Different supplement video"
            )
            supplemental.append(
                f'<p>{TITLES[mode]} · <a href="{ref}/out/final.mp4">独立成片</a> · <a href="{ref}/video_plan.json">计划</a> · <a href="{ref}/src/Segment_1.tsx" download>下载场景源码</a></p>'
            )
    if r["batch"] == "base1500":
        supplemental.append(
            f'<p><a href="../../view1k_20261220/index.html#v/{r["ordinal"]}">原始轨迹回放 ↗</a></p>'
        )
    tail = "".join(supplemental)
    href = "../index.html#explore"
    filename = fn(tid)
    (root / "cases" / filename).write_text(f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'self' file:; media-src 'self' file:; base-uri 'none'">
<title>轨迹 {tid} · MotionTaste</title><link rel="stylesheet" href="../assets/site.css"></head>
<body><main class="case-shell"><nav class="top"><a class="brand" href="{href}"><span class="mark"></span>MotionTaste</a><a href="{href}">← 返回数据浏览器</a></nav>
<section class="case-body"><div><div class="kicker">{state} / {r["batch"]} / {r["licence_class"]}</div>
<h1>{tid}</h1><p class="brief">{html.escape(r["brief"])}</p>
<p class="muted">{r["canvas"]["width"]} × {r["canvas"]["height"]} · 30 fps · {r["frames"] // 30} 秒 · {r["frames"]} 帧</p>
<p>单轮样本　{modes or "无"}</p>{tail}</div>
<figure><video controls playsinline muted preload="metadata" src="../{link}"></video>
<figcaption>完整轨迹成片 · 等时长预览 · 视频编号 {r["ordinal"]}</figcaption></figure></section>
<section class="case-panel"><div class="kicker">01 / SUPERVISION</div><h2>哪些回合参与训练</h2>
<p>Agent 文件第 {p[0]:,} 行，共 {p[1]:,} 个 token。{p[5]} 个回合计入损失，监督 {p[2]:,} 个 token，其中推理 {p[3]:,} 个。</p>
<div class="scroll"><table><thead><tr><th>轮次</th><th>工具</th><th>结果</th><th>监督 token</th><th>推理 token 或跳过原因</th></tr></thead><tbody>{actions(ep["turns"])}</tbody></table></div></section>
<section class="case-panel"><div class="kicker">02 / OBSERVATIONS</div><h2>工具返回的画面</h2><p>按实际输入顺序排列，可能包含修改前的版本。点开可查看大图。</p><div class="observation">{images}</div></section>
<section class="case-panel"><div class="kicker">03 / SOURCE</div><h2>交片时的文件</h2><p>由已保存的写入和编辑操作重建。以下源码只作文本展示。</p>{code}</section>
<footer><a href="{href}">← 数据浏览器</a><small>MP4 SHA-256　{r["video_sha256"]}</small></footer></main></body></html>""")


def fn(tid):
    require(re.fullmatch(r"[A-Za-z0-9_-]+", tid), "Unsafe task")
    return tid + ".html"


def catalog(root, folder, preview=False):
    release = root / folder
    proof = read(release / "verified.json")
    stats = read(release / "statistics.json")
    summary = read(release / "summary.json")
    require(
        sha(release / "summary.json") == proof["summary"]
        and sha(release / "subjects.jsonl") == summary["files"]["subjects.jsonl"],
        "Source mismatch",
    )
    subjects = {x["task"]: x for x in rows(release / "subjects.jsonl")}
    films = movie_index(root)
    site = root / "assets"
    site.mkdir(exist_ok=True)
    (root / "cases").mkdir(exist_ok=True)
    require(preview or set(subjects) == films.keys(), "Preview coverage gap")
    lookup = {}
    for stream in ("agent", "single"):
        manifest = release / stream / "verified.json"
        require(sha(manifest) == proof["files"][stream + "/verified.json"], "Processor output changed")
        for part, info in read(manifest).items():
            path = release / stream / (part + ".jsonl")
            require(sha(path) == info["sha256"], "Changed input data")
            for i, (ep, c) in enumerate(zip(rows(path), info["checks"], strict=True), 1):
                key = ep.get("source", ep["task"])
                require(ep["task"] == c["task"] and key in subjects, "Record mismatch")
                row = subjects[key]
                if preview and key not in films:
                    continue
                mode = ep["mode"] if stream == "single" else "repair" if part == "repair" else "agent"
                if key not in lookup:
                    require(re.fullmatch(r"[A-Za-z0-9_-]+", key), "Unsafe identifier")
                    lookup[key] = [
                        key,
                        row["ordinal"],
                        row["split"],
                        row["brief"],
                        row["licence_class"],
                        row["same_plan"],
                        row["frames"],
                        row["language"],
                        {},
                        row["batch"],
                    ]
                labels = lookup[key][8]
                require(mode not in labels, "Repeated mode")
                labels[mode] = index_row(c, i)
                if mode == "agent":
                    movie, frames, digest = films[key]
                    require(
                        frames == row["frames"] and digest == row["video_sha256"] == ep["mp4_sha256"],
                        "Source movie mismatch",
                    )
                    source_pages(root, folder, row, ep, labels[mode], movie)
                    image = (
                        ep["images"][-2] if len(ep["images"]) >= 2 else next(iter(ep["images"]), None)
                    )
                    supplementary = {
                        k: f"results/{v['source']}/{key}/out/final.mp4"
                        for k, v in row["single"].items()
                        if v["movie"]
                    }
                    lookup[key].extend([movie, image, supplementary])
    card_posters(root, lookup)
    cards = []
    for j, (part, tid, label, description, ratio) in enumerate(FEATURED):
        row = subjects[tid]
        modes = [k for k, v in row["single"].items() if v["source"] == part]
        require(len(modes) == 1 or preview, "Sample not in the delivery")
        if not modes:
            continue
        movie = f"results/{part}/{tid}/out/final.mp4"
        require(sha(root / movie) == row["single"][modes[0]]["movie"], "Unverified featured sample")
        poster = f"assets/example-{j}.jpg"
        thumbnails(root / movie, root / poster, ratio, row["frames"])
        cards.append([part, tid, label, description, movie, poster, modes[0], row["frames"] // 30])
    info = {
        "examples": cards,
        "stats": stats,
        "folder": folder,
        "labels": TITLES,
        "agent": summary["agent"],
        "single": summary["single"],
        "split": summary["split"],
        "checks": proof["checks"],
        "obs": summary["image_files"],
        "excluded": summary["excluded"],
        "rows": sorted(lookup.values(), key=lambda r: r[1]),
    }
    if not preview:
        info["coverage"] = read(root / "quality/coverage.json")
        require(
            info["coverage"]["release"] == sha(release / "verified.json"), "Different coverage version"
        )
        balance = read(root / "billing/summary.json")
        info["bill"] = {
            k: balance[k]
            for k in (
                "initial",
                "remaining",
                "balance_change",
                "period",
                "tariff_url",
                "balance_url",
                "balance_at",
            )
        }
        info["archive_size"] = (root / "release.zip").stat().st_size
        info["archive_sha"] = (root / "release.zip.sha256").read_text().split()[0]
    script(site / "data.js", "CORPUS", info)
    for name in ("site.css", "sft.js"):
        shutil.copyfile(WEB / name, site / name)
    shutil.copyfile(WEB / "sft.html", root / "index.html")
    print(
        "Catalog",
        len(lookup),
        Counter(k for r in lookup.values() for k in r[8]),
        len(cards),
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--folder", default="release")
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    require(re.fullmatch(r"release|checkpoints/[0-9]+", a.folder), "Unsafe path")
    catalog(a.root, a.folder, a.preview)
