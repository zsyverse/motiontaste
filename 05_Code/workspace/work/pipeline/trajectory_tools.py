"""把一次 Codex 运行还原成两种训练数据：智能体轨迹（简单工具调用格式）和修改样本（固定流程第 5 阶段）。

  python3 trajectory_tools.py convert <工作区>    # 读 trace/，写 trace/agent.json 和 trace/revise_samples.jsonl

依赖（由 make_contract_batch.py 在运行时生成）：
  trace/session.jsonl    Codex 的会话记录（已去掉私人说明）
  trace/index.jsonl      记录器的快照索引：{"t": 时间戳, "kind": "file"|"image", "path": 工作区内路径, "snap": 快照文件}
  trace/snaps/           快照文件

9B 智能体用的工具（与 Codex 的具体工具无关，按文件变化和脚本调用还原）：
  write_file / edit_file / read_file / run / view_images / finish，定义在 video_pipeline/harness/task.py（与推理逐字相同）。
  read_file 只还原“读 compile 生成的 src/theme.ts、src/Root.tsx”；Codex 读自己写的文件、任务说明等探索命令不转。
"""
import difflib
import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get("VIDEO_PIPELINE_ROOT") or Path(__file__).resolve().parents[2] / "video_pipeline")))
from pipeline.contract import build_revise_messages  # noqa: E402  修改步骤的提示词与推理流水线共用

TRACKED = re.compile(r"^(video_plan\.json|src/Shared\.tsx|src/Segment_\d+\.tsx)$")
SCRIPT = re.compile(r"\./(compile|validate|audit|check)\.sh(?:\s+([\w,]+))?")
PRIVATE = re.compile(r"AGENTS\.md instructions|bandwagon|搬瓦工|80\.251\.", re.I)

# 系统提示和 tools 只有一份，在执行框架里（video_pipeline/harness/task.py）：训练样本和 9B 推理逐字相同
from harness.task import AGENT_SYSTEM, AGENT_TOOLS  # noqa: E402
from pipeline.contract import compile_plan  # noqa: E402

GENERATED = re.compile(r"src/(theme\.ts|Root\.tsx)")
READ_CMD = re.compile(r"\b(?:cat|head|tail|sed -n|nl)\b(?!\s*>)([^|;&\n`]*)")   # 一条读文件的命令及其参数


def _generated_file(plan_text: str, ws: Path, name: str) -> str | None:
    """按当时的规划重新编译，得到那一刻的 src/theme.ts 或 src/Root.tsx（编译是确定的；规划当时不合格就返回 None）。"""
    import tempfile
    from pipeline.contract import contract_of
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "src").mkdir()
        (t / "video_plan.json").write_text(plan_text, encoding="utf-8")
        try:
            plan, _ = compile_plan(t, *contract_of(ws))
        except Exception:  # noqa: BLE001
            return None
        f = t / name
        return f.read_text(encoding="utf-8") if plan is not None and f.exists() else None


_HOME = r"(?:/Users/[^/\s\"']+|/home/[^/\s\"']+|/root)"  # macOS 和 Linux 服务器的家目录
HOME_RE = re.compile(_HOME + r"/(?:[^/\s\"']+/)*?video_pipeline/[^/\s\"']+/[^/\s\"']+/")
HOME_ANY = re.compile(_HOME + r"(?=[/\s\"']|$)")


USER_RE = re.compile(rf"\b{re.escape(Path.home().name)}\b")
# 家目录之外的绝对路径（服务器上工作区的真实路径在网络盘，依赖包在本地盘）：工作区内的改成相对路径，依赖包的改成 node_modules/
_SEG = r"[^/\s\"'\\()\[\]]+"
WS_ANY = re.compile(rf"(?:/{_SEG})+?/video_pipeline/batch_{_SEG}/{_SEG}/")
_ABS = r"(?:file://)?(?:(?<![.\w/])|(?<=\\n))/"   # 绝对路径的开头（前面可以是 JSON 里的换行 \\n）
NM_ANY = re.compile(rf"(?:(?:\.\./)+(?=tmp/)|{_ABS})(?:{_SEG}/)*?node_modules/")
VP_ANY = re.compile(rf"{_ABS}(?:{_SEG}/)*?video_pipeline/(?=renderer/)")


def scrub(text: str) -> str:
    """导出前去掉本机路径和用户名：工作区内的绝对路径改成相对路径，其余家目录换成 ~，
    其他位置出现的用户名（如 ls -l 的属主）换成 user（参考 Roller 的导出脱敏）。"""
    return USER_RE.sub("user", HOME_ANY.sub("~", VP_ANY.sub("", NM_ANY.sub("node_modules/", WS_ANY.sub("", HOME_RE.sub("", text))))))


def snapshot_context(ws: Path) -> dict:
    """按内容记录本次运行的输入文件（Roller：运行前对输入和上下文文件做内容快照）。私人的全局说明只记摘要。"""
    out = {}
    for name in ("TASK.md", "PLAN_FORMAT.md", "compile.sh", "validate.sh", "check.sh", "audit.sh", "contract.json"):
        f = ws / name
        if f.exists():
            out[name] = {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "policy": "full"}
    for priv in (Path.home() / "AGENTS.md", Path.home() / ".codex/AGENTS.md"):
        if priv.exists():
            out[str(priv).replace(str(Path.home()), "~")] = {"sha256": hashlib.sha256(priv.read_bytes()).hexdigest(), "policy": "hash"}
    return out


def _ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def clean_session(src: Path, dst: Path) -> int:
    """复制 Codex 会话记录，去掉含私人说明的消息（全局 AGENTS.md 等）。返回去掉的条数。"""
    dropped, out = 0, []
    for line in src.read_text(encoding="utf-8").splitlines():
        if PRIVATE.search(line):
            dropped += 1
            continue
        out.append(line)
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dropped


SIGNATURE = {"compile": re.compile(r"^(OK: src/theme|FAILED:)", re.M), "validate": re.compile(r"^(OK|FAILED:)\s*$", re.M),
             "audit": re.compile(r"^verdict: ", re.M), "check": re.compile(r"^exit=\d", re.M)}


def _output_chunks(output) -> list[str]:
    """Codex 一次调用里可能并行跑了几条命令：按命令拆开各自的输出。"""
    parts = output if isinstance(output, list) else [{"text": str(output)}]
    chunks = []
    for p in parts:
        t = p.get("text", "") if isinstance(p, dict) else str(p)
        for m in re.finditer(r'"output":"((?:[^"\\]|\\.)*)"', t):
            try:
                chunks.append(json.loads(f'"{m.group(1)}"'))
            except Exception:  # noqa: BLE001
                pass
    return [c for c in chunks if c.strip()]


def _script_output(script: str, output) -> str:
    """挑出属于这个脚本的那段输出（按脚本输出的特征）；找不到时返回空串，不拿别的命令的输出充数。"""
    for c in _output_chunks(output):
        m = SIGNATURE[script].search(c)
        if not m:
            continue
        # 一段输出里可能连着几个脚本的结果（如 ./compile.sh && ./validate.sh）：从本脚本特征处切到下一个脚本特征处
        starts = sorted({x.start() for sig in SIGNATURE.values() for x in sig.finditer(c)})
        end = next((st for st in starts if st > m.start()), len(c))
        # 本脚本特征之后若跟着无关命令的输出（如 ls -l），只保留到第一个空行或明显的列表行之前
        seg = c[m.start():end]
        seg = re.split(r"\n(?=[-d]r[-w][-x])", seg)[0]
        return seg.strip()[-6000:]
    return ""


def _output_text(output) -> str:
    """Codex exec 输出：去掉包装，取出命令真正的 stdout。"""
    parts = output if isinstance(output, list) else [{"text": str(output)}]
    texts = []
    for p in parts:
        t = p.get("text", "") if isinstance(p, dict) else str(p)
        for m in re.finditer(r'"output":"((?:[^"\\]|\\.)*)"', t):
            try:
                texts.append(json.loads(f'"{m.group(1)}"'))
            except Exception:  # noqa: BLE001
                pass
    return "\n".join(x for x in texts if x.strip())[-6000:]


def _edits(old: str, new: str) -> list[dict]:
    """把一次文件变化拆成若干 edit_file（old 片段带足上下文保证唯一）；改动太大时返回空，由调用方改用 write_file。"""
    a, b = old.splitlines(keepends=True), new.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    ops = [op for op in sm.get_opcodes() if op[0] != "equal"]
    changed = sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in ops)
    if not ops or changed > 0.4 * max(len(a), 1) or len(ops) > 12:
        return []
    out = []
    for _, i1, i2, j1, j2 in ops:
        ctx = 0
        while True:
            lo, hi = max(0, i1 - ctx), min(len(a), i2 + ctx)
            frag = "".join(a[lo:hi])
            if frag and old.count(frag) == 1:
                break
            if lo == 0 and hi == len(a):
                return []
            ctx += 1
        out.append({"old": frag, "new": "".join(a[lo:i1]) + "".join(b[j1:j2]) + "".join(a[i2:hi])})
    # 依次应用要能得到 new
    cur = old
    for e in out:
        if cur.count(e["old"]) != 1:
            return []
        cur = cur.replace(e["old"], e["new"], 1)
    return out if cur == new else []


def revise_rows(ws: Path, turns: list[dict]) -> list[dict]:
    """从轨迹的各轮（{text, ops}）切出修改样本。Codex 轨迹（convert）和自写执行框架（harness_agent.py）共用。"""
    # 修改样本：初稿齐全且做过检查之后，每一段“检查 → 连续的文件修改”算一轮
    revise, state, seen_check, last_audit, imgs_since = [], {}, False, "", []
    draft_done = False
    block = None
    seg_files = lambda st: [p for p in st if p.startswith("src/Segment_")]  # noqa: E731
    last_text = ""
    for t in turns:
        if t.get("text") and not any(o["tool"] in ("write_file", "edit_file") for o in t["ops"]):
            last_text = t["text"]
        for o in t["ops"]:
            if o["tool"] in ("write_file", "edit_file"):
                if draft_done and seen_check:
                    if block is None:
                        block = {"before": dict(state), "audit": last_audit, "images": list(imgs_since[-4:]), "ops": [],
                                 "why": t.get("text", "")}
                    block["ops"].append(o)
                p = o["args"]["path"]
                state[p] = o["args"]["content"] if o["tool"] == "write_file" else state.get(p, "").replace(o["args"]["old"], o["args"]["new"], 1)
            elif o["tool"] == "read_file":
                continue
            else:
                if block is not None:
                    revise.append(block)
                    block, seen_check, imgs_since = None, False, []
                if o["tool"] == "run" and re.match(r"\./(audit|check)\.sh", o["args"]["command"]):
                    seen_check = True
                    draft_done = draft_done or (("video_plan.json" in state) and bool(seg_files(state)))
                    if o["args"]["command"].startswith("./audit"):
                        last_audit = o.get("result", "")
                if o["tool"] == "view_images":
                    seen_check = True
                    imgs_since += o["images"]
    if block is not None:
        revise.append(block)
    elif draft_done and seen_check and "ACCEPT" in (last_audit or "") and imgs_since:
        # 最后一次检查之后没再改、直接收尾：做成“不用改”的样本（输出 []），让 9B 学会什么时候停
        revise.append({"before": dict(state), "audit": last_audit, "images": list(imgs_since[-4:]), "ops": [], "why": last_text})
    rows = []
    for r in revise:
        # 只留有明确触发原因的修改：看过静帧，或验收报了要修的问题（否则 9B 学到的是“无缘无故地改”）
        audit_issue = bool(re.search(r"\[(must fix|should fix)\]|FAILED|REJECT|REVIEW", r["audit"] or ""))
        if not r["images"] and not audit_issue:
            continue
        msgs = build_revise_messages(r["before"], r["audit"], [{"type": "image", "file": i["snap"]} for i in r["images"]])
        rows.append({"type": "revise", "task": ws.name, "no_change": not r["ops"], "messages": msgs + [
            {"role": "assistant", "reasoning_content": r["why"].strip(),
             "content": json.dumps([{"tool": o["tool"], **o["args"]} for o in r["ops"]], ensure_ascii=False)}],
            "trigger": {"images": len(r["images"]), "audit_issue": audit_issue}})
    return rows


def convert(ws: Path) -> dict:
    trace = ws / "trace"
    index = [json.loads(l) for l in (trace / "index.jsonl").read_text().splitlines() if l.strip()]
    events = []
    for l in (trace / "session.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(l)
        except Exception:  # noqa: BLE001
            continue
        p = d.get("payload") or {}
        if d.get("type") == "response_item" and p.get("type") in ("custom_tool_call", "custom_tool_call_output", "message"):
            events.append((_ts(d["timestamp"]), p))
    calls, outputs, messages = {}, {}, []
    for t, p in events:
        if p["type"] == "custom_tool_call":
            calls[p.get("call_id")] = (t, str(p.get("input", "")))
        elif p["type"] == "custom_tool_call_output":
            outputs[p.get("call_id")] = (t, p.get("output"))
        elif p.get("role") == "assistant":
            txt = "".join(c.get("text", "") for c in p.get("content") or [] if isinstance(c, dict))
            messages.append((t, txt))
    order = sorted(calls.items(), key=lambda kv: kv[1][0])

    files_state: dict[str, str] = {}
    file_snaps = [x for x in index if x["kind"] == "file"]
    img_snaps = [x for x in index if x["kind"] == "image"]
    fi = 0
    turns = []          # [{text, ops: [...]}]
    views_total = views_found = 0
    view_helpers: dict[str, tuple[str, str]] = {}   # 存下来的看图函数名 -> (目录, 扩展名)
    pending_run = None
    msg_i = 0
    bounds = [kv[1][0] for kv in order] + [float("inf")]
    for k, (cid, (t0, code)) in enumerate(order):
        t_next = bounds[k + 1]
        t_out = outputs.get(cid, (t0, None))[0]
        out_txt = _output_text(outputs.get(cid, (0, ""))[1])
        text = []
        while msg_i < len(messages) and messages[msg_i][0] <= t0:
            text.append(messages[msg_i][1])
            msg_i += 1
        ops = []
        # 文件变化：本次调用开始之后、下一次调用开始之前出现的快照
        while fi < len(file_snaps) and file_snaps[fi]["t"] < t_next:
            s = file_snaps[fi]
            fi += 1
            if s["t"] < t0 - 1:
                continue
            new = (trace / "snaps" / s["snap"]).read_text(encoding="utf-8")
            old = files_state.get(s["path"])
            if old == new:
                continue
            eds = _edits(old, new) if old is not None else []
            if eds:
                ops += [{"tool": "edit_file", "args": {"path": s["path"], **e}} for e in eds]
            else:
                ops.append({"tool": "write_file", "args": {"path": s["path"], "content": new}})
            files_state[s["path"]] = new
        # 脚本调用
        raw_out = outputs.get(cid, (0, ""))[1]
        for m in SCRIPT.finditer(code):
            cmd = f"./{m.group(1)}.sh" + (f" {m.group(2)}" if m.group(2) else "")
            op = {"tool": "run", "args": {"command": cmd}, "result": _script_output(m.group(1), raw_out), "script": m.group(1)}
            ops.append(op)
        # 读 compile 生成的文件（cat / head src/theme.ts 等）-> read_file，结果按当时的规划重新编译得到整份文件
        # （执行框架的 read_file 也是返回整份）。读自己写的文件、TASK.md 等探索命令照旧不转。
        for name in dict.fromkeys("src/" + g for m in READ_CMD.finditer(code) for g in GENERATED.findall(m.group(1))):
            body = _generated_file(files_state["video_plan.json"], ws, name) if "video_plan.json" in files_state else None
            if body:
                ops.append({"tool": "read_file", "args": {"path": name}, "result": body})
        # 后台命令：之后轮询（write_stdin）拿到的输出补给还没拿到结果的脚本调用
        if "write_stdin" in code:
            for op in reversed([o for t in turns for o in t["ops"]] + ops):
                if op["tool"] == "run" and not op.get("result"):
                    op["result"] = _script_output(op["script"], raw_out)
                    if op["result"]:
                        break
        # 看图。Codex 的写法很多：字面路径（单帧或自己拼的缩略图）；目录放在变量里、文件名单独列出
        # （base + "frame_00000.jpeg"）；模板路径（`${root}/frame_${String(n).padStart(5,"0")}.jpeg`）配一组帧号。
        paths = []
        if "view_image" in code:
            paths = re.findall(r"(out/[\w./-]+\.(?:jpe?g|png))", code)
            vi = code.find("view_image")
            ctx = code[max(0, vi - 600): vi + 400]
            folder = "out/audit/" if "out/audit" in ctx else "out/stills/" if "out/stills" in ctx else \
                ("out/audit/" if "out/audit" in code and "out/stills" not in code else "out/stills/")
            names = re.findall(r"(?<![/\w])(frame_\d+\.(?:jpe?g|png))", code)
            paths += [folder + n for n in names]
            tpl = re.search(r"frame_\$\{[^}]*\}\.(jpe?g|png)", code)
            if tpl:
                upto = code[:code.find("view_image")]
                lists = re.findall(r"\[((?:\s*[\"']?\d+[\"']?\s*,?)+)\]", upto) or re.findall(r"\[((?:\s*[\"']?\d+[\"']?\s*,?)+)\]", code)
                for grp in lists[-1:]:
                    paths += [f"{folder}frame_{int(n):05d}.{tpl.group(1)}" for n in re.findall(r"\d+", grp)]
        # 另一种写法（gpt-6.3-astra 常用）：先 store("show", `…view_image({path: ".../frame_"+String(n).padStart(5,"0")+".jpeg"})…`)
        # 存一个看图函数，之后各次调用里用 load("show") 传帧号：eval(load("show"))([0,120]) / (0,137) / for (const k of [..]) …(k)
        for m in re.finditer(r"store\(\s*[\"'](\w+)[\"']\s*,\s*`((?:[^`\\]|\\.)*)`", code):
            if "view_image" in m.group(2):
                ext = re.search(r"\.(jpe?g|png)", m.group(2))
                view_helpers[m.group(1)] = ("out/audit/" if "out/audit" in m.group(2) else "out/stills/", ext.group(1) if ext else "jpeg")
        rest = re.sub(r"store\(\s*[\"']\w+[\"']\s*,\s*`(?:[^`\\]|\\.)*`\s*\)", "", code)
        used_helper = False
        for m in re.finditer(r"load\(\s*[\"'](\w+)[\"']\s*\)\s*\)\s*\(([^)]*)\)", rest):
            if m.group(1) not in view_helpers:
                continue
            folder, ext = view_helpers[m.group(1)]
            # 参数里直接写路径的：out/ 下的按路径取；题目自带图片（public/ 下）不是渲染结果，跳过
            args = re.sub(r"[\"'][^\"']*public/[^\"']*[\"']", "", m.group(2))
            lit = re.findall(r"(out/[\w./-]+\.(?:jpe?g|png))", args)
            if not lit and not args.strip(" ,") and "public/" in m.group(2):
                continue
            used_helper = True
            paths += lit
            nums = re.findall(r"\d+", re.sub(r"[\"'][^\"']*[\"']", "", args) if lit else args)
            if lit and not nums:
                continue
            if not nums:  # 参数是循环变量：取这次调用前最近的一组帧号
                lists = re.findall(r"\[((?:\s*\d+\s*,?)+)\]", rest[:m.start()])
                nums = re.findall(r"\d+", lists[-1]) if lists else []
            paths += [f"{folder}frame_{int(n):05d}.{ext}" for n in nums]
        # 只看题目自带图片（public/ 下）的不算：这些图在样本里直接附在用户消息后面，不需要还原成看图调用
        asset_only = not paths and not used_helper and "public/" in rest
        if ("view_image" in code or used_helper) and not asset_only:
            views_total += 1
        if paths:
            imgs = []
            for pth in dict.fromkeys(paths):
                cands = [x for x in img_snaps if x["path"] == pth and x["t"] <= t_out + 2]
                if cands:
                    imgs.append({"path": pth, "snap": "snaps/" + cands[-1]["snap"]})
                elif (ws / pth).exists() and (ws / pth).stat().st_mtime <= t_out + 2:
                    # 记录器没拍到（老版本只拍 out/stills 和 out/audit），但文件之后没被改过：现在补一份快照
                    snap = f"late_{pth.replace('/', '__')}"
                    (trace / "snaps" / snap).write_bytes((ws / pth).read_bytes())
                    imgs.append({"path": pth, "snap": "snaps/" + snap})
            if imgs:
                views_found += 1
                ops.append({"tool": "view_images", "args": {"paths": [i["path"] for i in imgs]}, "images": imgs})
        if ops or text:
            turns.append({"text": "\n".join(x for x in text if x).strip(), "ops": ops})
    final_text = "\n".join(m[1] for m in messages[msg_i:]).strip()
    turns.append({"text": "", "ops": [{"tool": "finish", "args": {"summary": final_text}}]})
    turns = [t for t in turns if t["ops"]]

    task = (ws / "TASK.md").read_text(encoding="utf-8")
    fmt = (ws / "PLAN_FORMAT.md").read_text(encoding="utf-8")
    user = task + "\n\n---\n\n" + fmt
    from pipeline.contract import workspace_media
    media = workspace_media(ws)
    if media:  # 带图片的题目：图片附在任务说明后面（推理时 harness/run.py 也这样发）
        parts = [{"type": "text", "text": user}]
        for m in media:
            snap = "asset__" + m["sandbox_path"].replace("/", "__")
            (trace / "snaps" / snap).write_bytes((ws / "public" / m["sandbox_path"]).read_bytes())
            parts.append({"type": "image", "file": "snaps/" + snap})
        user = parts
    msgs = [{"role": "system", "content": AGENT_SYSTEM},
            {"role": "user", "content": user}]
    for n, t in enumerate(turns):
        tcs = [{"id": f"c{n}_{i}", "name": o["tool"], "arguments": o["args"]} for i, o in enumerate(t["ops"])]
        # Codex 每步前写出的说明放进 reasoning_content（Qwen 模板渲染成 <think>）；这是它写给人看的解释，不是内部推理
        msgs.append({"role": "assistant", "content": "", "reasoning_content": t["text"], "tool_calls": tcs})
        for tc, o in zip(tcs, t["ops"]):
            if o["tool"] == "view_images":
                res = [{"type": "image", "file": i["snap"]} for i in o["images"]]
            elif o["tool"] == "run":
                res = o.get("result") or "(no output)"
                o.pop("script", None)
            elif o["tool"] == "read_file":
                res = o["result"]
            elif o["tool"] == "finish":
                continue
            else:
                res = "ok"
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": res})
    msgs = json.loads(scrub(json.dumps(msgs, ensure_ascii=False)))
    agent = {"tools": AGENT_TOOLS, "messages": msgs}
    (trace / "agent.json").write_text(json.dumps(agent, ensure_ascii=False, indent=1), encoding="utf-8")

    rows = revise_rows(ws, turns)
    (trace / "revise_samples.jsonl").write_text("".join(scrub(json.dumps(r, ensure_ascii=False)) + "\n" for r in rows), encoding="utf-8")
    n_ops = sum(len(t["ops"]) for t in turns)
    stats = {"view_calls": views_total, "view_calls_recovered": views_found}
    (trace / "convert_stats.json").write_text(json.dumps(stats))
    return {"turns": len(turns), "ops": n_ops, "revise_samples": len(rows), **stats,
            "tool_counts": {k: sum(o["tool"] == k for t in turns for o in t["ops"]) for k in ("write_file", "edit_file", "read_file", "run", "view_images", "finish")}}


if __name__ == "__main__":
    if sys.argv[1] == "convert":
        print(json.dumps(convert(Path(sys.argv[2]).resolve()), ensure_ascii=False))
