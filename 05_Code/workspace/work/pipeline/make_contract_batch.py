"""建一批“Codex 自由写、按数据格式交”的工作区，并（可选）逐条/并行跑 Codex。

  python3 make_contract_batch.py <批次名> <任务 jsonl> [--run N] [--no-setup]
任务 jsonl 每行：{"task_id", "prompt", "canvas": {"width","height","fps","durationInFrames"}}（即提示词池 / manifest 的格式）。
带图片的题目（I2V）多一项 "assets": [{"file": "assets/x.png", "width", "height"}]，图片从 ASSETS_ROOT（默认 seed_sources/prompt_pool）拷进工作区 public/。
工作区在 video_pipeline/<批次名>/<task_id>/。--run N 表示建好后用 N 路并行跑 Codex（渲染服务要先指向这个批次：
  python3 codex_render_server.py video_pipeline/<批次名>）。
验收：python3 contract_tools.py audit <工作区>；导出：python3 contract_tools.py export <批次目录> <输出.jsonl>
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
V = Path(os.environ.get("VIDEO_PIPELINE_ROOT") or Path(__file__).resolve().parents[2] / "video_pipeline")  # 服务器上目录结构不同时用环境变量 VIDEO_PIPELINE_ROOT 指定
TOOLS = Path(__file__).resolve().parent / "contract_tools.py"
PORT = int(os.environ.get("RENDER_PORT", "8766"))
MODEL = os.environ.get("CODEX_MODEL", "gpt-6.3-astra")  # 教师模型；换模型时用环境变量 CODEX_MODEL
# 本机 Codex 配了 node_repl 这个 MCP 服务时把它关掉；没配的机器上不能带这个参数（会报 config 错误，直接退出）
_CFG = Path.home() / ".codex/config.toml"
NO_NODE_REPL = ["-c", "mcp_servers.node_repl.enabled=false"] if _CFG.exists() and "[mcp_servers.node_repl" in _CFG.read_text(errors="ignore") else []
# Codex 的本地数据库（sqlite）默认在 ~/.codex，家目录在网络盘上时几十个进程抢锁，一次请求从 30 秒拖到几分钟。
# 环境变量 CODEX_SQLITE_HOME 或本脚本同目录的 CODEX_SQLITE_HOME 文件里写一个本地盘目录，Codex 就把数据库放那里（会话记录仍在 ~/.codex/sessions）。
_SQ = Path(__file__).resolve().parent / "CODEX_SQLITE_HOME"
SQLITE_HOME = os.environ.get("CODEX_SQLITE_HOME") or (_SQ.read_text().strip() if _SQ.exists() else "")
CODEX_ENV = {**os.environ, **({"CODEX_SQLITE_HOME": SQLITE_HOME} if SQLITE_HOME else {})}
if SQLITE_HOME:
    Path(SQLITE_HOME).mkdir(parents=True, exist_ok=True)
    Path(SQLITE_HOME).chmod(0o700)
sys.path.insert(0, str(V))
from pipeline.planner_v1 import PLANNER_SYSTEM_PROMPT  # noqa: E402
from pipeline.contract import install_media, task_media  # noqa: E402
from harness.task import task_text  # noqa: E402  任务说明只有 harness/task.py 这一份，造数据和推理共用
# 题目自带图片（I2V）的存放处：题目里的 file 是相对这个目录的路径（assets/xxx.png）
ASSETS_ROOT = Path(os.environ.get("ASSETS_ROOT") or Path(__file__).resolve().parents[2] / "seed_sources/prompt_pool")

def plan_format() -> str:
    fmt = PLANNER_SYSTEM_PROMPT
    intro = fmt.split("\n", 1)[0]
    fmt = fmt.replace(intro, "# Plan format (`video_plan.json`)\n\nThe plan is a training target for a planner model, and each segment of it is "
                      "the input a coder model will get, so it must describe everything needed to draw each segment. Write it in this "
                      "format and follow these rules.", 1)
    return fmt.replace("Output exactly one valid JSON object and nothing else.", "The file must be one valid JSON object.")


def setup(batch: str, tasks: list[dict]) -> Path:
    b = V / batch
    b.mkdir(exist_ok=True)
    tpl = V / "renderer/template"
    fmt = plan_format()
    for t in tasks:
        d = b / t["task_id"]
        (d / "src").mkdir(parents=True, exist_ok=True)
        (d / "public").mkdir(exist_ok=True)
        (d / "out").mkdir(exist_ok=True)
        c = t["canvas"]
        dur = round(c["durationInFrames"] / c["fps"])
        w, h = c["width"], c["height"]
        for f in ("index.ts", "style.css"):
            (d / "src" / f).write_text((tpl / f).read_text())
        (d / "package.json").write_text('{"name":"codex-contract","private":true,"type":"module"}')
        (d / "PLAN_FORMAT.md").write_text(fmt)
        media = task_media(t.get("assets"))
        install_media(d, media, ASSETS_ROOT)
        (d / "contract.json").write_text(json.dumps({"duration_s": dur, "width": w, "height": h, **({"assets": media} if media else {})}))
        (d / "TASK.md").write_text(task_text(t["prompt"], w, h, dur, media))
        if not (d / "run_summary.json").exists():  # 重新运行同一批（续跑）时不覆盖已写入的用时
            (d / "run_summary.json").write_text(json.dumps({"prompt": t["prompt"], "model": f"codex {MODEL} (free-form, delivered in data format)",
                                                            "planSource": "Codex 自己写的规划（按格式交）"}, ensure_ascii=False, indent=1))
        scripts = {
            "compile.sh": "# Validate video_plan.json and generate src/theme.ts, src/Root.tsx, src/LayoutProbe.tsx. Run after every plan change.\n"
                          f'cd "$(dirname "$0")"; PYTHONDONTWRITEBYTECODE=1 {sys.executable} {TOOLS} compile .\n',
            "validate.sh": "# Check the delivery format (plan + segment files + import rules). Must print OK before you finish.\n"
                           f'cd "$(dirname "$0")"; PYTHONDONTWRITEBYTECODE=1 {sys.executable} {TOOLS} validate .\n',
            "check.sh": "# Render stills at the given frames (comma separated) into out/stills/frame_XXXXX.jpeg, or the full video with \"full\".\n"
                        "# usage: ./check.sh 0,90,300      ./check.sh full\n"
                        f'curl -s --max-time 1800 "http://127.0.0.1:{PORT}/render?task={t["task_id"]}&frames=$1"\n',
            "audit.sh": "# Measure sample frames of every shot: required texts on screen / clear / long enough, overlap, clipping. Prints the verdict.\n"
                        f'curl -s --max-time 1800 "http://127.0.0.1:{PORT}/audit?task={t["task_id"]}"\n',
        }
        for name, body in scripts.items():
            (d / name).write_text("#!/bin/sh\n" + body)
            (d / name).chmod(0o755)
    return b


class Recorder(threading.Thread):
    """Codex 运行期间每 0.3 秒看一次工作区：规划 / Shared / 各段代码的每个新版本、每张新渲染的静帧都存一份快照，
    记下时间，供 trajectory_tools.py 把会话记录还原成简单工具调用。"""

    def __init__(self, d: Path):
        super().__init__(daemon=True)
        self.d, self.stop, self.seq = d, threading.Event(), 0
        self.seen: dict[str, tuple] = {}
        self.trace = d / "trace"
        shutil.rmtree(self.trace, ignore_errors=True)
        (self.trace / "snaps").mkdir(parents=True)
        self.index = open(self.trace / "index.jsonl", "w")

    def scan(self) -> None:
        cands = [self.d / "video_plan.json", self.d / "src/Shared.tsx", *sorted((self.d / "src").glob("Segment_*.tsx"))]
        # out/ 下所有图片：单帧、验收帧，以及 Codex 自己拼的缩略图（review.jpg 之类）
        cands += [f for f in sorted((self.d / "out").rglob("*")) if f.suffix.lower() in (".jpeg", ".jpg", ".png")]
        for f in cands:
            try:
                st = f.stat()
            except FileNotFoundError:
                continue
            rel = str(f.relative_to(self.d))
            key = (st.st_mtime_ns, st.st_size)
            if self.seen.get(rel) == key:
                continue
            self.seen[rel] = key
            self.seq += 1
            snap = f"{self.seq:05d}_{rel.replace('/', '__')}"
            try:
                shutil.copy2(f, self.trace / "snaps" / snap)
            except FileNotFoundError:
                continue
            kind = "image" if f.suffix.lower() in (".jpeg", ".jpg", ".png") else "file"
            self.index.write(json.dumps({"t": st.st_mtime_ns / 1e9, "kind": kind, "path": rel, "snap": snap}) + "\n")
            self.index.flush()

    def run(self) -> None:
        while not self.stop.is_set():
            self.scan()
            time.sleep(0.3)
        self.scan()
        self.index.close()


def finish_trace(d: Path) -> str:
    """保存去掉私人说明的 Codex 会话记录，转换成智能体轨迹和修改样本，并回放检查轨迹能还原出最终文件。"""
    sys.path.insert(0, str(TOOLS.parent))
    import trajectory_tools as tt
    m = re.search(r"session id:\s*(\S+)", (d / "codex.log").read_text(errors="ignore"))
    src = next(Path.home().glob(f".codex/sessions/*/*/*/*{m.group(1)}*.jsonl"), None) if m else None
    if not src:
        return "no session"
    dropped = tt.clean_session(src, d / "trace/session.jsonl")
    info = tt.convert(d)
    agent = json.loads((d / "trace/agent.json").read_text())
    files: dict[str, str] = {}
    for msg in agent["messages"]:
        for tc in msg.get("tool_calls") or []:
            a = tc["arguments"]
            if tc["name"] == "write_file":
                files[a["path"]] = a["content"]
            elif tc["name"] == "edit_file":
                files[a["path"]] = files.get(a["path"], "").replace(a["old"], a["new"], 1)
    finals = {str(p.relative_to(d)): p.read_text() for p in [d / "video_plan.json", d / "src/Shared.tsx", *(d / "src").glob("Segment_*.tsx")] if p.exists()}
    replay_ok = all(files.get(k) == v for k, v in finals.items())
    # 运行信息与训练资格（参考 Roller：执行状态、转换状态、验收结果分开记录；不合格的不进训练集）
    log = (d / "codex.log").read_text(errors="ignore")
    ver = re.search(r"OpenAI Codex v([\d.]+)", log)
    tok = re.search(r"tokens used\s*\n\s*([\d,]+)", log)
    final_msg = agent["messages"][-1] if agent["messages"] else {}
    exclusions = []
    if not (d / "out/final.mp4").exists():
        exclusions.append("execution_failed")
    if not replay_ok:
        exclusions.append("conversion_mismatch")
    fin = [tc for m in agent["messages"] for tc in (m.get("tool_calls") or []) if tc["name"] == "finish"]
    if not fin or not fin[-1]["arguments"].get("summary", "").strip():
        exclusions.append("empty_final_answer")
    info = {"task": d.name, "harness": "codex-cli", "harness_version": ver.group(1) if ver else None,
            "model": MODEL, "reasoning_effort": "high", "reasoning": "not_observable (encrypted; only short summaries)",
            "tokens_used": int(tok.group(1).replace(",", "")) if tok else None, "context": tt.snapshot_context(d),
            "conversion": {**info, "replay_ok": replay_ok, "private_lines_dropped": dropped,
                           "method": "file snapshots + script outputs mapped to write_file/edit_file/run/view_images; exploration commands (cat/ls/rg) dropped"},
            "exclusions": exclusions}
    (d / "trace/info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    c = info["conversion"]
    return f"trace: {c['turns']} turns, {c['tool_counts']}, revise samples {c['revise_samples']}, replay {'OK' if replay_ok else 'MISMATCH'}, private lines dropped {dropped}, exclusions {exclusions or 'none'}"


def run_one(d: Path) -> str:
    # 可以同时开多个本脚本跑同一批（加并行不用停掉正在跑的）：做完的跳过，没做的先占位，占不到说明别的进程在做
    if (d / "trace/info.json").exists():
        return f"{d.name}: already done"
    try:
        os.close(os.open(d / ".claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return f"{d.name}: taken by another runner"
    start = time.time()
    rec = Recorder(d)
    rec.start()
    with open(d / "codex.log", "w") as log:
        subprocess.run(["codex", "exec", "--skip-git-repo-check", "-s", "workspace-write",
                        "-c", "sandbox_workspace_write.network_access=true", "-m", MODEL,
                        "-c", 'model_reasoning_effort="high"', *NO_NODE_REPL,
                        "--disable", "plugins", "-C", str(d), "Read TASK.md in this directory and do the task it describes."],
                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=CODEX_ENV)
    rec.stop.set()
    rec.join()
    el = round(time.time() - start)
    s = json.loads((d / "run_summary.json").read_text())
    s["elapsedSec"] = el
    (d / "run_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1))
    try:
        tr = finish_trace(d)
    except Exception as e:  # noqa: BLE001
        tr = f"trace failed: {e}"
    # 最终验收走渲染服务（串行）：并行时在服务外直接渲染会和别的任务抢资源，打包偶尔崩溃，被误判成 reject
    try:
        import urllib.request
        gate = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/audit?task={d.name}", timeout=1800).read().decode().splitlines()[:1]
    except Exception:  # noqa: BLE001  渲染服务没开时退回直接验收
        gate = subprocess.run([sys.executable, str(TOOLS), "audit", str(d)], capture_output=True, text=True).stdout.splitlines()[:1]
    return f"{d.name}: {el}s, mp4={'yes' if (d / 'out/final.mp4').exists() else 'no'}, {gate[0] if gate else 'audit failed'}; {tr}"


if __name__ == "__main__":
    batch, src = sys.argv[1], Path(sys.argv[2])
    tasks = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    # --no-setup：不重建工作区，只加入并行（给正在跑的批次加几路 Codex 时用，避免重写别的进程正在用的文件）
    b = V / batch if "--no-setup" in sys.argv else setup(batch, tasks)
    print(f"{len(tasks)} workspaces in {b}")
    if "--run" in sys.argv:
        n = int(sys.argv[sys.argv.index("--run") + 1])
        override = Path(__file__).resolve().parent / "CODEX_PARALLEL"  # 这个文件里写了数字就用它（排着队的批次启动时读，不用改排队命令）
        if override.exists() and override.read_text().strip().isdigit() and "--no-setup" not in sys.argv:
            n = int(override.read_text().strip())
        with ThreadPoolExecutor(n) as ex:
            todo = [b / t["task_id"] for t in tasks if not (b / t["task_id"] / "trace/info.json").exists()]  # 跑完的跳过，可断点续跑
            print(f"{len(tasks) - len(todo)} already done, {len(todo)} to run", flush=True)
            for line in ex.map(run_one, todo):
                print(line, flush=True)
