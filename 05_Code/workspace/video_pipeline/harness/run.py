"""智能体执行框架：一个模型用 6 个工具（write_file / edit_file / read_file / run / view_images / finish）做完一条视频。

  python3 -m harness.run --prompt "..." --project-dir project_x --width 1920 --height 1080 --duration 20 --model qwen3.5-9b
  python3 -m harness.run --tasks tasks.jsonl --batch-dir batch_x --model qwen3.5-9b [--parallel 2]
      tasks.jsonl 每行：{"task_id", "prompt", "canvas": {"width", "height", "fps", "durationInFrames"}}
      带图片的题目（I2V）多一项 "assets": [{"file": "assets/x.png", "width", "height"}]（单条时用 --assets 给同样的 JSON）；
      图片从 --assets-root 拷进工作区 public/，并附在第一条用户消息后面发给模型。

和分阶段流水线 run_v2.py 是并列的两种推理方式：run_v2 每一步是一次独立调用，这里是一段带工具的连续对话。
模型通过 OpenAI 兼容接口的工具调用接入（--base-url，可用逗号给多个地址轮流用；密钥读环境变量 HARNESS_API_KEY）。
vLLM 要带 --enable-auto-tool-choice --tool-call-parser hermes 启动。
发给模型的消息与训练样本同格式：系统提示、用户消息、tools 见 harness/task.py。

  --max-steps 40        模型最多回复多少次
  --max-images 4        一次请求里最多带几张图（较早的图在请求里省略，轨迹里全部保留）；一次 view_images 也不能超过这个数
  --one-observation     一次回复最多一个 run / view_images 且放在最后，违反的回复整条不执行
  --no-thinking         本地模型关闭思考（默认开：训练样本每一轮都有 reasoning_content）

提交（finish）不直接信任：框架只拿交付的文件在干净目录里从头编译、检查、验收、渲染，全部通过才接受，
成片以这次重渲染的为准；没通过就把原因作为 finish 的结果发回，模型可以接着改（做法来自 Video-Coder 的执行框架）。
run_summary.json 的 exclusions 记录这条轨迹不能当训练数据的原因（从未渲染成功、超出预算、含无效工具调用等）。

产物（<项目目录>/）：video_plan.json、src/*.tsx、out/final.mp4、out/quality_gate.json、run_summary.json、
  trace/agent.json（完整轨迹，训练样本格式）、trace/calls.jsonl（每次模型调用）、trace/snaps/（模型看过的图）。
中断后用同样的命令重跑，会从 trace/turns.json 记录的那一步接着做；已经有 run_summary.json 的不重跑。
"""
import argparse
import base64
import itertools
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from pipeline.contract import install_media, task_media

from .task import AGENT_SYSTEM, AGENT_TOOLS, ROOT, user_message
from .tools import Workspace

REQUIRED = {t["name"]: t["parameters"]["required"] for t in AGENT_TOOLS}
_RR = itertools.count()


def setup(d: Path, prompt: str, width: int, height: int, duration_s: int, media: list[dict] | None = None, assets_root: str = "") -> None:
    for sub in ("src", "public", "out", "trace"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    for f in ("index.ts", "style.css"):
        (d / "src" / f).write_text((ROOT / "renderer/template" / f).read_text())
    (d / "package.json").write_text('{"name":"harness-project","private":true,"type":"module"}')
    media = media or []
    install_media(d, media, Path(assets_root))
    for m in media:  # 模型看到的题目图片也存进 trace/snaps，轨迹里按这个路径引用（和造数据的转换脚本同名）
        (d / "trace/snaps").mkdir(exist_ok=True)
        shutil.copy(d / "public" / m["sandbox_path"], d / "trace" / _asset_snap(m))
    (d / "contract.json").write_text(json.dumps({"duration_s": duration_s, "width": width, "height": height, **({"assets": media} if media else {})}))
    (d / "task.json").write_text(json.dumps({"prompt": prompt, "width": width, "height": height, "duration_s": duration_s,
                                             **({"media": media} if media else {})}, ensure_ascii=False, indent=1))


def _asset_snap(m: dict) -> str:
    return "snaps/asset__" + m["sandbox_path"].replace("/", "__")


def first_user(task: dict):
    """第一条用户消息：纯文字题目是一段文字；带图片的题目是 [文字, 图片…]。"""
    media = task.get("media") or []
    text = user_message(task["prompt"], task["width"], task["height"], task["duration_s"], media)
    return [{"type": "text", "text": text}] + [{"type": "image", "file": _asset_snap(m)} for m in media] if media else text


def to_messages(turns: list[dict], user) -> list[dict]:
    """轨迹的存储格式：assistant 带 reasoning_content 和 tool_calls（arguments 是对象），tool 消息是文本或图片列表。"""
    msgs = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": user}]
    for n, t in enumerate(turns):
        tcs = [{"id": f"c{n}_{i}", "name": o["tool"], "arguments": o["args"]} for i, o in enumerate(t["ops"])]
        msgs.append({"role": "assistant", "content": "", "reasoning_content": t["text"], "tool_calls": tcs})
        for tc, o in zip(tcs, t["ops"]):
            if o.get("images"):
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": [{"type": "image", "file": i["snap"]} for i in o["images"]]})
            elif "result" in o:
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": o["result"]})
    return msgs


def to_request(turns: list[dict], user, trace: Path, max_images: int) -> list[dict]:
    """发给接口的消息：arguments 写成 JSON 字符串，图片嵌成 data URL；只带最近的 max_images 张图（按一次 view_images 整组取舍）。"""
    keep, n = set(), 0
    for o in reversed([o for t in turns for o in t["ops"] if o.get("images")]):
        if n + len(o["images"]) > max_images:
            break
        n += len(o["images"])
        keep.update(i["snap"] for i in o["images"])
    out = []
    for m in to_messages(turns, user):
        if m.get("tool_calls"):
            m["tool_calls"] = [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"], ensure_ascii=False)}}
                               for tc in m["tool_calls"]]
        if m["role"] == "user" and isinstance(m["content"], list):  # 题目图片：每次请求都带，不占 max_images
            m["content"] = [p if p["type"] == "text" else
                            {"type": "image_url", "image_url": {"url": f"data:{'image/png' if p['file'].endswith('.png') else 'image/jpeg'};base64,"
                                                                       f"{base64.b64encode((trace / p['file']).read_bytes()).decode()}"}}
                            for p in m["content"]]
        elif isinstance(m["content"], list):
            imgs = [i["file"] for i in m["content"]]
            if imgs[0] in keep:
                parts = [{"type": "text", "text": f"{len(imgs)} frame(s):"}]
                for f in imgs:
                    mime = "image/png" if f.endswith(".png") else "image/jpeg"
                    parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode((trace / f).read_bytes()).decode()}"}})
                m["content"] = parts
            else:
                m["content"] = f"{len(imgs)} frame(s) shown earlier, omitted here"
        out.append(m)
    return out


class ModelError(Exception):
    """kind：context_limit（不重试）/ format（带说明重问）/ api（重试）。"""

    def __init__(self, kind: str, msg: str, record: dict | None = None):
        super().__init__(msg)
        self.kind, self.record = kind, record or {}


def ask(messages: list[dict], args) -> tuple[str, list[dict], dict]:
    """一次模型调用。返回 (这一步的说明, 工具调用, 调用记录)。"""
    urls = [u.strip().rstrip("/") for u in args.base_url.split(",") if u.strip()]
    payload = {"model": args.model, "messages": messages, "tools": [{"type": "function", "function": t} for t in AGENT_TOOLS],
               "temperature": args.temperature, "max_tokens": args.max_tokens}
    if args.model.lower().startswith("qwen"):
        payload["chat_template_kwargs"] = {"enable_thinking": not args.no_thinking}
        payload["top_p"] = 0.95
    try:
        r = requests.post(f"{urls[next(_RR) % len(urls)]}/chat/completions", json=payload, timeout=1800,
                          headers={"Authorization": f"Bearer {os.environ.get('HARNESS_API_KEY', 'EMPTY')}"})
    except requests.RequestException as e:
        raise ModelError("api", str(e)[:300]) from e
    if r.status_code == 400 and re.search(r"context length|maximum context|too long|input tokens", r.text, re.I):
        raise ModelError("context_limit", r.text[:300])
    if r.status_code != 200:
        raise ModelError("api", f"HTTP {r.status_code}: {r.text[:300]}")
    try:
        data = r.json()
        choice = data["choices"][0]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise ModelError("api", f"HTTP 200 without choices: {r.text[:300]}") from e
    msg, usage = choice.get("message") or {}, data.get("usage") or {}
    content = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.DOTALL).strip()
    rec = {"prompt_tokens": int(usage.get("prompt_tokens") or 0), "completion_tokens": int(usage.get("completion_tokens") or 0),
           "finish_reason": choice.get("finish_reason"),
           "reply": {"content": msg.get("content"), "reasoning_content": msg.get("reasoning_content"), "tool_calls": msg.get("tool_calls")}}
    if choice.get("finish_reason") == "length":
        raise ModelError("format", "your reply was cut off by the output limit; write less per reply (one file at a time)", rec)
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        a = fn.get("arguments")
        try:
            a = json.loads(a) if isinstance(a, str) else a
        except ValueError:
            raise ModelError("format", f"arguments of {fn.get('name')} are not valid JSON", rec) from None
        if fn.get("name") not in REQUIRED or not isinstance(a, dict):
            raise ModelError("format", f"unknown tool or bad arguments: {str(fn)[:200]}", rec)
        missing = [k for k in REQUIRED[fn["name"]] if k not in a]
        if missing:
            raise ModelError("format", f"{fn['name']}: missing arguments {missing}", rec)
        calls.append({"name": fn["name"], "arguments": a})
    kinds = [c["name"] for c in calls]
    if not calls:
        raise ModelError("format", "no tool call in the reply; every reply must call a tool (call finish when the video is done)", rec)
    if "finish" in kinds and len(calls) > 1:
        raise ModelError("format", "finish must be the only call in its reply", rec)
    if args.one_observation and any(k in ("run", "view_images") for k in kinds[:-1]):
        raise ModelError("format", "at most one run / view_images call per reply, and it must be the last call", rec)
    return (msg.get("reasoning_content") or msg.get("reasoning") or "").strip() or content, calls, rec


def run_one(d: Path, args) -> dict:
    task = json.loads((d / "task.json").read_text())
    user = first_user(task)
    ws, trace = Workspace(d, args.max_images), d / "trace"
    turns, past, stop, note, bad, fmt_errors = [], [], "step_limit", "", 0, 0
    if (trace / "turns.json").exists():  # 接着上次中断的地方做
        turns = json.loads((trace / "turns.json").read_text())
        past = [json.loads(l) for l in (trace / "calls.jsonl").read_text().splitlines() if l.strip()]
        print(f"  {d.name}: resuming after step {len(turns)}", flush=True)
    start = time.time() - (past[-1]["t"] if past else 0)
    n_calls, fmt_errors = len(past), sum("format_error" in p for p in past)
    usage = {k: sum(p[k] for p in past) for k in ("prompt_tokens", "completion_tokens")}
    max_prompt = max([p["prompt_tokens"] for p in past], default=0)
    log = open(trace / "calls.jsonl", "a", encoding="utf-8")
    while len(turns) < args.max_steps:
        msgs = to_request(turns, user, trace, args.max_images) + ([{"role": "user", "content": note}] if note else [])
        err = None
        for attempt in range(3):  # 接口出错重试 3 次
            try:
                text, calls, rec = ask(msgs, args)
                err = None
                break
            except ModelError as e:
                err = e
                if e.kind != "api":
                    break
                time.sleep(5 * (attempt + 1))
        rec = err.record if err else rec
        if rec:
            n_calls += 1
            usage = {k: usage[k] + rec[k] for k in usage}
            max_prompt = max(max_prompt, rec["prompt_tokens"])
            log.write(json.dumps({"call": n_calls, "step": len(turns) + 1, "t": round(time.time() - start), **rec,
                                  **({"format_error": str(err)} if err else {})}, ensure_ascii=False) + "\n")
            log.flush()
        if err and err.kind == "format":  # 不记进轨迹，带着说明重问，最多连续 3 次
            bad, fmt_errors = bad + 1, fmt_errors + 1
            if bad >= 3:
                stop = "bad_format"
                break
            note = f"[harness] Your last reply was not executed: {err}. Reply again."
            continue
        if err:
            stop = "context_limit" if err.kind == "context_limit" else f"model_error: {str(err)[:200]}"
            break
        bad, note, ops, done = 0, "", [], False
        for c in calls:
            res = ws.execute(c["name"], c["arguments"])
            ops.append({"tool": c["name"], "args": c["arguments"], **res})
            done = c["name"] == "finish" and not res
        turns.append({"text": text, "ops": ops})
        (trace / "turns.json").write_text(json.dumps(turns, ensure_ascii=False))
        print(f"  {d.name} step {len(turns)}: {[o['tool'] for o in ops]} prompt={rec['prompt_tokens']} t={round(time.time() - start)}s", flush=True)
        if done:
            stop = "finished"
            break
    log.close()
    (trace / "agent.json").write_text(json.dumps({"tools": AGENT_TOOLS, "messages": to_messages(turns, user)}, ensure_ascii=False, indent=1), encoding="utf-8")
    flat = [o for t in turns for o in t["ops"]]
    v = ws.verification if stop == "finished" else ws.verify()  # 没走到提交的也重跑一遍，记下交付物停在什么状态
    tool_errors = sum(str(o.get("result", "")).startswith("error:") for o in flat)
    # 无效调用只算格式错和越界的调用；edit_file 没匹配上、提交被拒是正常的试错，不算
    invalid = sum(bool(re.match(r"error: (command not allowed|.* is not a file you may write|give 1 to )", str(o.get("result", "")))) for o in flat)
    # 轨迹能否当训练数据（Video-Coder 的清洗规则：从未渲染成功、超出回合或上下文预算、含无效工具调用的都丢弃）
    exclusions = [name for name, hit in (("never_rendered", not v["rendered"]), ("not_accepted", not v["accepted"]),
                                         ("budget_exceeded", stop in ("step_limit", "context_limit")),
                                         ("run_failed", stop not in ("finished", "step_limit", "context_limit")),
                                         ("invalid_tool_calls", fmt_errors + invalid > 0)) if hit]
    summary = {"prompt": task["prompt"], "model": args.model, "pipeline": "harness", "canvas": [task["width"], task["height"]],
               "duration_s": task["duration_s"], "stop": stop, "accepted": stop == "finished" and v["accepted"], "rendered": v["rendered"],
               "final_verdict": v["verdict"], "verification": v["report"], "exclusions": exclusions,
               "elapsed_s": round(time.time() - start, 1), "steps": len(turns), "model_calls": n_calls,
               "llm_usage": {**usage, "max_prompt_tokens": max_prompt},
               "tool_counts": {t["name"]: sum(o["tool"] == t["name"] for o in flat) for t in AGENT_TOOLS},
               "tool_errors": tool_errors, "format_errors": fmt_errors,
               "settings": {"max_steps": args.max_steps, "max_images": args.max_images, "one_observation": args.one_observation,
                            "thinking": not args.no_thinking, "temperature": args.temperature, "max_tokens": args.max_tokens}}
    (d / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prompt")
    ap.add_argument("--project-dir")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--duration", type=int, default=20)
    ap.add_argument("--assets", help='带图片的题目（单条）：JSON 列表 [{"file": "assets/x.png", "width": 1200, "height": 800}]')
    ap.add_argument("--assets-root", default=str(ROOT.parent / "seed_sources/prompt_pool"), help="题目图片的根目录（file 相对它）")
    ap.add_argument("--tasks")
    ap.add_argument("--batch-dir")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--base-url", default=os.environ.get("HARNESS_BASE_URL", "http://127.0.0.1:31064/v1,http://127.0.0.1:31067/v1"))
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--max-images", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--one-observation", action="store_true")
    ap.add_argument("--no-thinking", action="store_true")
    args = ap.parse_args()
    if args.tasks:
        jobs = []
        for l in Path(args.tasks).read_text().splitlines():
            if l.strip():
                t = json.loads(l)
                c = t["canvas"]
                jobs.append((Path(args.batch_dir) / t["task_id"], t["prompt"], c["width"], c["height"], round(c["durationInFrames"] / c["fps"]), task_media(t.get("assets"))))
    else:
        jobs = [(Path(args.project_dir), args.prompt, args.width, args.height, args.duration, task_media(json.loads(args.assets) if args.assets else None))]
    todo = []
    for d, prompt, w, h, dur, media in jobs:
        d = d.resolve()
        if (d / "run_summary.json").exists():
            print(f"{d.name}: already done, skipped")
            continue
        if not (d / "trace/turns.json").exists():
            setup(d, prompt, w, h, dur, media, args.assets_root)
        todo.append(d)
    with ThreadPoolExecutor(max(1, args.parallel)) as ex:
        for s in ex.map(lambda d: run_one(d, args), todo):
            print(json.dumps({k: s[k] for k in ("stop", "accepted", "final_verdict", "exclusions", "elapsed_s", "steps", "model_calls", "llm_usage", "tool_counts")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
