"""自己的执行框架：模型只用 5 个工具（write_file / edit_file / run / view_images / finish）做完一条视频，
框架执行工具并把结果发回，直接产出智能体轨迹（格式与 trajectory_tools.py 还原出的 Codex 轨迹相同）。

  python3 harness_agent.py <批次名> <任务 jsonl> [--model codex-gpt-6.2-sol] [--parallel 3] [--max-steps 40]
                           [--max-images N] [--one-observation 0|1]

两种调用模型的方式，按模型名自动选：
  codex-*   文本协议：工具说明写进系统提示，模型在回复末尾写一个 JSON 块（codex exec 没有自定义工具调用）。
  其他      原生工具调用：OpenAI 兼容接口的 tools / tool_calls（qwen3.5-9b 走 vLLM，MiniMax 走官方接口）。
            发出去的消息与训练样本（contract_tools.to_openai）是同一种格式，系统提示就是 AGENT_SYSTEM。
            vLLM 要带 --enable-auto-tool-choice --tool-call-parser hermes 启动。

--max-images       一次请求里最多带几张图（较早的图在请求里省略，轨迹里全部保留）；默认 codex 16，其他 4
                   （9B 服务的 --limit-mm-per-prompt 是 4）。一次 view_images 也不能超过这个数。
--one-observation  1 = 一次回复最多一个 run / view_images，且放在最后；违反的回复整条不执行、不记入轨迹。
                   默认 codex 开（拿它当老师时要它看到结果再往下做），其他模型关（训练数据里一轮可以有多个调用）。

中断后（额度用完、进程被杀）用同样的命令重跑：有 trace/turns.json 而没有 trace/info.json 的条目从断点接着做。

与另外两类数据的代码分开：
  Codex 自己的智能体轨迹 → make_contract_batch.py + trajectory_tools.py
  分阶段流水线           → video_pipeline/pipeline/run_v2.py
本文件只复用工作区的搭建（make_contract_batch.setup）、工具定义和修改样本的切法（trajectory_tools）。
渲染服务由本脚本自己起在 HARNESS_RENDER_PORT（默认 8767），不占用 Codex 批次的 8766。
"""
import base64
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.dont_write_bytecode = True
PORT = os.environ.get("HARNESS_RENDER_PORT", "8767")
os.environ["RENDER_PORT"] = PORT  # make_contract_batch 在导入时读它，写进 check.sh / audit.sh
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_contract_batch as mcb  # noqa: E402
import trajectory_tools as tt  # noqa: E402
from pipeline import llm  # noqa: E402

RUN_OK = re.compile(r"^\./(?:compile|validate|audit)\.sh$|^\./check\.sh (?:full|\d+(?:,\d+)*)$")
IMG_OK = re.compile(r"^out/[\w./-]+\.(?:jpe?g|png)$")
TOOL_ARGS = {t["name"]: t["parameters"]["required"] for t in tt.AGENT_TOOLS}

PROTOCOL = """

## How you act

You cannot touch the workspace yourself. You act only through these tools; the harness executes them and sends you the results in the next message:

{tools}

Every reply has exactly this shape: first 1-3 sentences saying what you are about to do and why (after stills or an audit: what you saw and what you will change), then one fenced JSON block:

```json
{{"tool_calls": [{{"name": "<tool>", "arguments": {{...}}}}]}}
```

Rules: nothing after the JSON block. Calls in one reply are executed in order. {step_rule} `write_file` / `edit_file` accept only `video_plan.json`, `src/Shared.tsx` and `src/Segment_<N>.tsx`. `run` accepts only `./compile.sh`, `./validate.sh`, `./audit.sh`, `./check.sh <frames>` and `./check.sh full`. `view_images` takes at most {max_images} paths. Call `finish` alone, after `./check.sh full` printed `exit=0`. You have at most {max_steps} replies."""
STEP_RULE = ("A reply may hold several `write_file` / `edit_file` calls, but at most one `run` or `view_images` call, and that call must be the last one: "
             "you see its result before you decide anything else (write a file and run the script that checks it; then, in the next reply, look at "
             "the result). Do not write code that depends on a result you have not seen yet.")


class Config:
    def __init__(self, model: str, max_steps: int, max_images: int | None, one_observation: bool | None):
        self.model, self.max_steps = model, max_steps
        self.text_protocol = llm.is_codex_model(model)
        self.max_images = max_images if max_images is not None else (16 if self.text_protocol else 4)
        self.one_observation = one_observation if one_observation is not None else self.text_protocol


def check_calls(calls, cfg: Config) -> list[dict]:
    """检查一次回复里的工具调用；不合格抛 ValueError（整条回复不执行）。"""
    if not isinstance(calls, list) or not calls:
        raise ValueError("no tool call in the reply")
    for c in calls:
        if not isinstance(c, dict) or c.get("name") not in TOOL_ARGS or not isinstance(c.get("arguments"), dict):
            raise ValueError(f"bad tool call: {str(c)[:200]}")
        missing = [k for k in TOOL_ARGS[c["name"]] if k not in c["arguments"]]
        if missing:
            raise ValueError(f"{c['name']}: missing arguments {missing}")
    kinds = [c["name"] for c in calls]
    if "finish" in kinds and len(calls) > 1:
        raise ValueError("finish must be the only call in its reply")
    if cfg.one_observation and any(k in ("run", "view_images") for k in kinds[:-1]):
        raise ValueError("at most one run / view_images call per reply, and it must be the last call; nothing was executed")
    return [{"name": c["name"], "arguments": c["arguments"]} for c in calls]


def parse_reply(text: str) -> tuple[str, list]:
    """文本协议：回复 = 说明文字 + 一个 JSON 块。返回 (说明, 工具调用)。"""
    i = text.rfind("```json")
    j = text.find("{", i) if i >= 0 else text.find('{"tool_calls"')
    if j < 0:
        raise ValueError("no JSON block with tool_calls found")
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[j:])
    except ValueError as e:
        raise ValueError(f"the JSON block is not valid JSON ({e})") from e
    return text[: i if i >= 0 else j].strip(), obj.get("tool_calls") if isinstance(obj, dict) else None


class Workspace:
    def __init__(self, d: Path, max_images: int):
        self.d, self.max_images = d, max_images
        self.snaps = d / "trace/snaps"
        self.snaps.mkdir(parents=True, exist_ok=True)
        self.seq = len(list(self.snaps.iterdir()))

    def execute(self, name: str, a: dict) -> dict:
        """执行一个工具调用，返回 {"result": 文本} 或 {"images": [{path, snap}]}；finish 成功时返回 {}。"""
        if name in ("write_file", "edit_file"):
            if not tt.TRACKED.match(str(a["path"])):
                return {"result": f"error: {a['path']} is not a file you may write"}
            f = self.d / a["path"]
            if name == "write_file":
                f.write_text(str(a["content"]), encoding="utf-8")
                return {"result": "ok"}
            cur = f.read_text(encoding="utf-8") if f.exists() else ""
            n = cur.count(a["old"]) if a["old"] else 0
            if n != 1:
                return {"result": f"error: `old` occurs {n} times in {a['path']} (must be exactly once); nothing changed"}
            f.write_text(cur.replace(a["old"], str(a["new"]), 1), encoding="utf-8")
            return {"result": "ok"}
        if name == "run":
            cmd = str(a["command"]).strip()
            if not RUN_OK.match(cmd):
                return {"result": f"error: command not allowed: {cmd}"}
            try:
                r = subprocess.run(cmd.split(), cwd=self.d, capture_output=True, text=True, timeout=1900)
                return {"result": (r.stdout + r.stderr).strip()[-6000:] or "(no output)"}
            except subprocess.TimeoutExpired:
                return {"result": "error: timed out"}
        if name == "view_images":
            paths = [str(p) for p in a["paths"]] if isinstance(a["paths"], list) else []
            if not paths or len(paths) > self.max_images:
                return {"result": f"error: give 1 to {self.max_images} image paths per call"}
            bad = [p for p in paths if not IMG_OK.match(p) or ".." in p or not (self.d / p).is_file()]
            if bad:
                return {"result": f"error: no such image: {bad}"}
            imgs = []
            for p in paths:
                self.seq += 1
                snap = f"{self.seq:05d}_{p.replace('/', '__')}"
                (self.snaps / snap).write_bytes((self.d / p).read_bytes())
                imgs.append({"path": p, "snap": "snaps/" + snap})
            return {"images": imgs}
        if name == "finish":
            if not (self.d / "out/final.mp4").exists():
                return {"result": "error: out/final.mp4 does not exist yet; run ./check.sh full first"}
            return {}
        return {"result": f"error: unknown tool {name}"}


def to_messages(turns: list[dict], user: str) -> list[dict]:
    """轨迹的存储格式（与 trajectory_tools.convert 写出的 agent.json 相同）。"""
    msgs = [{"role": "system", "content": tt.AGENT_SYSTEM}, {"role": "user", "content": user}]
    for n, t in enumerate(turns):
        tcs = [{"id": f"c{n}_{i}", "name": o["tool"], "arguments": o["args"]} for i, o in enumerate(t["ops"])]
        msgs.append({"role": "assistant", "content": "", "reasoning_content": t["text"], "tool_calls": tcs})
        for tc, o in zip(tcs, t["ops"]):
            if o.get("images"):
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": [{"type": "image", "file": i["snap"]} for i in o["images"]]})
            elif "result" in o:
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": o["result"]})
    return msgs


def shown_images(turns: list[dict], max_images: int) -> set[str]:
    """这次请求里带上的图：从最近的往回数，凑满 max_images 为止（按一次 view_images 整组取舍）。"""
    keep, n = set(), 0
    for o in reversed([o for t in turns for o in t["ops"] if o.get("images")]):
        if n + len(o["images"]) > max_images:
            break
        n += len(o["images"])
        keep.update(i["snap"] for i in o["images"])
    return keep


def _data_url(f: Path) -> dict:
    mime = "image/png" if f.suffix == ".png" else "image/jpeg"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(f.read_bytes()).decode()}"}}


def ask_text(turns: list[dict], user: str, trace: Path, cfg: Config, note: str) -> tuple[str, list, dict]:
    """文本协议（codex）：工具说明写进系统提示，历史里的工具调用写回 JSON 块。返回 (说明, 工具调用, 记录)。"""
    tools = "\n".join(f"- `{t['name']}`: {t['description']} Arguments: {json.dumps(t['parameters']['properties'])}" for t in tt.AGENT_TOOLS)
    rule = STEP_RULE if cfg.one_observation else "Batch calls that belong together."
    out = [{"role": "system", "content": tt.AGENT_SYSTEM + PROTOCOL.format(tools=tools, step_rule=rule, max_steps=cfg.max_steps, max_images=cfg.max_images)},
           {"role": "user", "content": user}]
    keep = shown_images(turns, cfg.max_images)
    for n, t in enumerate(turns):
        calls = [{"name": o["tool"], "arguments": o["args"]} for o in t["ops"]]
        out.append({"role": "assistant", "content": t["text"] + "\n```json\n" + json.dumps({"tool_calls": calls}, ensure_ascii=False) + "\n```"})
        parts = []
        for o in t["ops"]:
            head = f"[result of {o['tool']}" + (f" {o['args'].get('path') or o['args'].get('command') or ''}]" if o["tool"] != "view_images" else "]")
            if o.get("images") and o["images"][0]["snap"] in keep:
                parts.append({"type": "text", "text": head + " " + ", ".join(i["path"] for i in o["images"])})
                parts += [_data_url(trace / i["snap"]) for i in o["images"]]
            elif o.get("images"):
                parts.append({"type": "text", "text": head + f" {len(o['images'])} frame(s) shown earlier, omitted here"})
            elif "result" in o:
                parts.append({"type": "text", "text": head + "\n" + o["result"]})
        left = cfg.max_steps - n - 1
        if left <= 5:
            parts.append({"type": "text", "text": f"[harness] {left} replies left."})
        out.append({"role": "tool", "content": parts})
    if note:
        out.append({"role": "user", "content": note})
    reply, usage = llm._codex_chat(out, cfg.model, timeout=1800)
    if not reply:
        raise RuntimeError("empty reply")
    rec = {"tokens": usage["total_tokens"], "reply": reply}
    try:
        text, calls = parse_reply(reply)
    except ValueError as e:
        return "", [], {**rec, "format_error": str(e)}
    return text, calls, rec


def ask_native(turns: list[dict], user: str, trace: Path, cfg: Config, note: str) -> tuple[str, list, dict]:
    """原生工具调用（OpenAI 兼容接口）。消息与训练样本同格式，只是较早的图省略、arguments 按接口要求写成 JSON 字符串。"""
    keep = shown_images(turns, cfg.max_images)
    msgs = []
    for m in to_messages(turns, user):
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"], ensure_ascii=False)}}
                               for tc in m["tool_calls"]]
        if isinstance(m.get("content"), list):
            imgs = m["content"]
            if imgs[0]["file"] in keep:
                m["content"] = [{"type": "text", "text": f"{len(imgs)} frame(s):"}] + [_data_url(trace / i["file"]) for i in imgs]
            else:
                m["content"] = f"{len(imgs)} frame(s) shown earlier, omitted here"
        msgs.append(m)
    if note:
        msgs.append({"role": "user", "content": note})
    base, key = llm.load_api_key(cfg.model)
    payload = {"model": cfg.model, "messages": msgs, "tools": [{"type": "function", "function": t} for t in tt.AGENT_TOOLS],
               "temperature": 0.4, "max_tokens": int(os.environ.get("HARNESS_MAX_TOKENS", "16384"))}
    if llm.is_local_model(cfg.model):
        # 训练样本的每一轮都有 reasoning_content（模板渲染成 <think>），推理时要开思考才对得上
        payload["chat_template_kwargs"] = {"enable_thinking": True}
        payload["top_p"] = 0.95
    r = requests.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=1800)
    if r.status_code == 400 and re.search(r"context length|maximum context|too long|input tokens", r.text, re.I):
        raise RuntimeError(f"context limit: {r.text[:300]}")
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    data = r.json()
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    usage = data.get("usage") or {}
    text = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip() or llm._strip_think_tags(msg.get("content") or "")
    rec = {"tokens": int(usage.get("total_tokens") or 0), "prompt_tokens": usage.get("prompt_tokens"),
           "reply": {"content": msg.get("content"), "reasoning_content": msg.get("reasoning_content"), "tool_calls": msg.get("tool_calls")}}
    if choice.get("finish_reason") == "length":
        return "", [], {**rec, "format_error": "your reply was cut off by the output limit; write less per reply (one file at a time)"}
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        try:
            calls.append({"name": fn.get("name"), "arguments": json.loads(args) if isinstance(args, str) else args})
        except ValueError:
            return "", [], {**rec, "format_error": f"arguments of {fn.get('name')} are not valid JSON"}
    return text, calls, rec


def run_one(d: Path, cfg: Config) -> str:
    start = time.time()
    ws = Workspace(d, cfg.max_images)
    trace = d / "trace"
    user = (d / "TASK.md").read_text(encoding="utf-8") + "\n\n---\n\n" + (d / "PLAN_FORMAT.md").read_text(encoding="utf-8")
    turns, tokens, calls, stop, note, bad_format = [], 0, 0, "step_limit", "", 0
    if (trace / "turns.json").exists():  # 接着上次中断的地方做：轨迹、用量、用时都接上
        turns = json.loads((trace / "turns.json").read_text())
        past = [json.loads(l) for l in (trace / "calls.jsonl").read_text().splitlines() if l.strip()] if (trace / "calls.jsonl").exists() else []
        tokens, calls = sum(p["tokens"] for p in past), len(past)
        start -= past[-1]["t"] if past else 0
        print(f"  {d.name}: resuming after step {len(turns)}", flush=True)
    ask = ask_text if cfg.text_protocol else ask_native
    log = open(trace / "calls.jsonl", "a", encoding="utf-8")
    while len(turns) < cfg.max_steps:
        err = None
        for attempt in range(3):  # 模型调用失败重试 3 次；额度用完、超出上下文不重试
            try:
                text, tcs, rec = ask(turns, user, trace, cfg, note)
                err = None
                break
            except Exception as e:  # noqa: BLE001
                err = e
                if re.search(r"usage limit|context limit", str(e)):
                    break
                time.sleep(5 * (attempt + 1))
        if err is not None:
            m = re.search(r"usage limit|context limit", str(err))
            stop = m.group(0).replace(" ", "_") if m else f"model_error: {str(err)[:200]}"
            break
        calls += 1
        tokens += rec["tokens"]
        log.write(json.dumps({"call": calls, "step": len(turns) + 1, "t": round(time.time() - start), **rec}, ensure_ascii=False) + "\n")
        log.flush()
        try:
            if rec.get("format_error"):
                raise ValueError(rec["format_error"])
            tcs = check_calls(tcs, cfg)
        except ValueError as e:  # 格式不对：不记进轨迹，带着说明重问，最多连续 3 次
            bad_format += 1
            if bad_format >= 3:
                stop = "bad_format"
                break
            note = f"[harness] Your last reply was not executed: {e}. Reply again."
            continue
        bad_format, note = 0, ""
        ops, done = [], False
        for c in tcs:
            res = ws.execute(c["name"], c["arguments"])
            ops.append({"tool": c["name"], "args": c["arguments"], **res})
            done = c["name"] == "finish" and not res
        turns.append({"text": text, "ops": ops})
        print(f"  {d.name} step {len(turns)}: {[o['tool'] for o in ops]} tokens={tokens} t={round(time.time() - start)}s", flush=True)
        (trace / "turns.json").write_text(json.dumps(turns, ensure_ascii=False))
        if done:
            stop = "finished"
            break
    log.close()
    el = round(time.time() - start)
    if stop == "usage_limit":  # 不写 info.json：额度恢复后用同样的命令重跑会从这里接着做
        return f"{d.name}: stopped by usage limit after step {len(turns)} ({tokens} tokens); rerun the same command to resume"

    scrub = lambda x: json.loads(tt.scrub(json.dumps(x, ensure_ascii=False)))  # noqa: E731
    (trace / "agent.json").write_text(json.dumps({"tools": tt.AGENT_TOOLS, "messages": scrub(to_messages(turns, user))}, ensure_ascii=False, indent=1), encoding="utf-8")
    # 切修改样本时不算执行失败的调用（文件没变、没看到图）
    rows = tt.revise_rows(d, [{"text": t["text"], "ops": [o for o in t["ops"] if not str(o.get("result", "")).startswith("error:")]} for t in turns])
    (trace / "revise_samples.jsonl").write_text("".join(tt.scrub(json.dumps(r, ensure_ascii=False)) + "\n" for r in rows), encoding="utf-8")
    # 回放检查：按轨迹里成功的 write_file / edit_file 重做一遍，必须得到工作区里的最终文件
    files: dict[str, str] = {}
    for o in (o for t in turns for o in t["ops"] if o.get("result") == "ok"):
        a = o["args"]
        files[a["path"]] = a["content"] if o["tool"] == "write_file" else files.get(a["path"], "").replace(a["old"], a["new"], 1)
    finals = {str(f.relative_to(d)): f.read_text(encoding="utf-8") for f in [d / "video_plan.json", d / "src/Shared.tsx", *(d / "src").glob("Segment_*.tsx")] if f.exists()}
    replay_ok = files == finals
    exclusions = []
    if not (d / "out/final.mp4").exists():
        exclusions.append("execution_failed")
    if not replay_ok:
        exclusions.append("conversion_mismatch")
    if stop != "finished":
        exclusions.append(stop.split(":")[0])
    flat = [o for t in turns for o in t["ops"]]
    info = {"task": d.name, "harness": f"harness_agent.py (5 tools, {'text protocol' if cfg.text_protocol else 'native tool calls'})",
            "model": cfg.model, "settings": {"max_steps": cfg.max_steps, "max_images": cfg.max_images, "one_observation": cfg.one_observation},
            "tokens_used": tokens, "model_calls": calls, "elapsed_s": el, "stop": stop, "context": tt.snapshot_context(d),
            "conversion": {"turns": len(turns), "ops": len(flat), "revise_samples": len(rows), "replay_ok": replay_ok, "method": "native (tool calls recorded as executed)",
                           "tool_counts": {k: sum(o["tool"] == k for o in flat) for k in ("write_file", "edit_file", "run", "view_images", "finish")},
                           "tool_errors": sum(str(o.get("result", "")).startswith("error:") for o in flat)},
            "exclusions": exclusions}
    (trace / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    s = json.loads((d / "run_summary.json").read_text())
    s.update({"elapsedSec": el, "model": f"{cfg.model} in harness_agent.py (5 tools)", "planSource": "自己的执行框架里模型写的规划"})
    (d / "run_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1))
    # 收尾验收走渲染服务（./audit.sh，服务端一次只处理一个请求）：几条同时各自渲染量测时结果不稳定
    gate = subprocess.run(["./audit.sh"], cwd=d, capture_output=True, text=True).stdout.splitlines()[:1] if finals else []
    return (f"{d.name}: {el}s, stop={stop}, steps={len(turns)}, calls={calls}, tokens={tokens}, mp4={'yes' if (d / 'out/final.mp4').exists() else 'no'}, "
            f"{gate[0] if gate else 'no audit'}; {info['conversion']['tool_counts']}, revise samples {len(rows)}, exclusions {exclusions or 'none'}")


if __name__ == "__main__":
    arg = lambda k, dflt=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else dflt  # noqa: E731
    num = lambda k: int(arg(k)) if arg(k) is not None else None  # noqa: E731
    batch = sys.argv[1]
    cfg = Config(arg("--model", "codex-gpt-6.2-sol"), int(arg("--max-steps", "40")), num("--max-images"),
                 None if arg("--one-observation") is None else arg("--one-observation") == "1")
    tasks = [json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines() if l.strip()]
    todo = [t for t in tasks if not (mcb.V / batch / t["task_id"] / "trace/info.json").exists()]  # 做完的不重跑
    fresh = [t for t in todo if not (mcb.V / batch / t["task_id"] / "trace/turns.json").exists()]  # 中断过的工作区不重建
    b = mcb.setup(batch, fresh) if fresh else mcb.V / batch
    server = subprocess.Popen([sys.executable, str(HERE / "codex_render_server.py"), str(b)], env={**os.environ, "RENDER_PORT": PORT})
    time.sleep(1)
    try:
        with ThreadPoolExecutor(int(arg("--parallel", "3"))) as ex:
            for line in ex.map(lambda t: run_one(b / t["task_id"], cfg), todo):
                print(line, flush=True)
    finally:
        server.terminate()
    print("ALL_DONE", flush=True)
