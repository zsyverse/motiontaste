"""Unified OpenAI-compatible Chat Completions client (OpenAI + MiniMax-M4).

除基本调用外负责三件事：
- 识别输出被截断（finish_reason == "length"）并交给调用方处理，而不是把半截代码送去编译；
- 空回复、缺 choices 的 200 响应按可重试错误处理；
- 线程安全地累计 token 用量，供 run_summary.json 记录。
"""

import base64
import hashlib
import itertools
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent

_USAGE_LOCK = threading.Lock()
_USAGE: dict[str, int] = {
    "calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "reasoning_tokens": 0,
    "truncated_calls": 0,
}


_BY_TAG: dict[str, dict[str, int]] = {}


def usage_snapshot() -> dict[str, int]:
    """返回进程内到目前为止累计的 token 用量。"""
    with _USAGE_LOCK:
        return dict(_USAGE)


def budget_snapshot() -> dict[str, dict[str, int]]:
    """按调用类型（tag）统计的调用次数与单次最大输入/输出 token。

    用来判断每类调用能否放进小模型的上下文窗口和输出上限。
    """
    with _USAGE_LOCK:
        return {tag: dict(v) for tag, v in sorted(_BY_TAG.items())}


def _record_usage(usage: dict[str, Any], truncated: bool, tag: str = "untagged") -> None:
    details = usage.get("completion_tokens_details") or {}
    with _USAGE_LOCK:
        t = _BY_TAG.setdefault(
            tag, {"calls": 0, "max_prompt_tokens": 0, "max_completion_tokens": 0, "sum_completion_tokens": 0, "truncated": 0}
        )
        t["calls"] += 1
        t["max_prompt_tokens"] = max(t["max_prompt_tokens"], int(usage.get("prompt_tokens") or 0))
        # 输出里去掉推理 token，才是模型真正要写出来的长度
        visible = int(usage.get("completion_tokens") or 0) - int(details.get("reasoning_tokens") or 0)
        t["max_completion_tokens"] = max(t["max_completion_tokens"], visible)
        t["sum_completion_tokens"] += visible
        t["truncated"] += int(truncated)
        _USAGE["calls"] += 1
        _USAGE["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        _USAGE["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        _USAGE["reasoning_tokens"] += int(details.get("reasoning_tokens") or 0)
        if truncated:
            _USAGE["truncated_calls"] += 1


def _load_env_var(var_name: str) -> str:
    val = os.environ.get(var_name, "").strip()
    if val:
        return val
    env_file = ROOT_DIR / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == var_name:
                    return v.strip().strip('"').strip("'")
    raise RuntimeError(f"{var_name} not found in environment or .env")


_LOCAL_RR = itertools.count()


def is_local_model(model: str) -> bool:
    """自建的 OpenAI 兼容服务（vLLM 上的开源小模型，例如 qwen3.5-9b）。"""
    return model.lower().startswith("qwen")


def is_deepseek_model(model: str) -> bool:
    """DeepSeek 官方接口（开源权重的教师模型，例如 deepseek-flash）：默认开思考，思考原文在 reasoning_content 里返回。"""
    return model.lower().startswith("deepseek")


def _local_base_url() -> str:
    """LOCAL_LLM_BASE_URLS：逗号分隔的多个地址（每张显卡一个服务），按请求轮询。"""
    raw = os.environ.get("LOCAL_LLM_BASE_URLS") or "http://127.0.0.1:31064/v1,http://127.0.0.1:31067/v1"
    urls = [u.strip().rstrip("/") for u in raw.split(",") if u.strip()]
    return urls[next(_LOCAL_RR) % len(urls)]


def load_api_key(model: str = "gpt-4.1") -> tuple[str, str]:
    """Return (base_url, api_key) based on model prefix."""
    if is_local_model(model):
        return _local_base_url(), "EMPTY"
    if model.lower().startswith("minimax"):
        return "https://api.minimaxi.com/v1", _load_env_var("MINIMAX_API_KEY")
    if is_deepseek_model(model):
        return "https://api.deepseek.com/v1", _load_env_var("DEEPSEEK_API_KEY")
    return "https://api.openai.com/v1", _load_env_var("OPENAI_API_KEY")


def encode_image_data_url(image_path: Path) -> str:
    data = image_path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    ext = image_path.suffix.lower().lstrip(".")
    mime = "image/png" if ext == "png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# ---- 调用记录：每次成功调用的完整输入输出，供导出训练样本 ----
_CALL_LOG_DIR: Optional[Path] = None
_CALL_LOG_LOCK = threading.Lock()
_CALL_SEQ = 0


def set_call_log(directory: Optional[Path]) -> None:
    """之后每次成功的模型调用都追加到 <directory>/calls.jsonl；图片另存到 <directory>/images/，记录里只留文件名。"""
    global _CALL_LOG_DIR
    _CALL_LOG_DIR = Path(directory) if directory else None
    if _CALL_LOG_DIR:
        (_CALL_LOG_DIR / "images").mkdir(parents=True, exist_ok=True)


def _log_call(record: dict[str, Any], messages: list[dict[str, Any]]) -> None:
    global _CALL_SEQ
    if _CALL_LOG_DIR is None:
        return
    slim: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                url = (part.get("image_url") or {}).get("url", "") if part.get("type") == "image_url" else ""
                if url.startswith("data:"):
                    head, b64 = url.split(",", 1)
                    raw = base64.b64decode(b64)
                    name = hashlib.sha1(raw).hexdigest()[:16] + (".png" if "png" in head else ".jpg")
                    target = _CALL_LOG_DIR / "images" / name
                    if not target.exists():
                        target.write_bytes(raw)
                    parts.append({"type": "image_file", "file": f"images/{name}"})
                else:
                    parts.append(part)
            slim.append({**msg, "content": parts})
        else:
            slim.append(msg)
    with _CALL_LOG_LOCK:
        _CALL_SEQ += 1
        line = json.dumps({"seq": _CALL_SEQ, "ts": round(time.time(), 2), **record, "messages": slim}, ensure_ascii=False)
        with (_CALL_LOG_DIR / "calls.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


CODEX_EFFORT = os.environ.get("CODEX_EFFORT", "high")


def is_codex_model(model: str) -> bool:
    """`codex-<模型名>`：通过本机 codex CLI（ChatGPT 账号登录）调用，例如 codex-gpt-6.2-sol。"""
    return model.lower().startswith("codex-")


def _codex_chat(messages: list[dict[str, Any]], model: str, timeout: int) -> tuple[str, dict[str, Any]]:
    """把对话拼成一段文本交给 `codex exec`：只读沙箱、空工作目录、关插件，不让它读文件或跑命令。
    图片（data URL）存成临时文件用 -i 附上。返回 (最后一条回复, 用量)。"""
    import base64
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="codex_llm_") as tmp:
        tmpd = Path(tmp)
        images: list[str] = []
        blocks = ["You are being used as a plain language model inside an automated pipeline. "
                  "Do not run commands, read files or use tools; answer directly in your final message, "
                  "following the output format the instructions below ask for."]
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                texts = []
                for part in content:
                    if part.get("type") == "text":
                        texts.append(part.get("text", ""))
                    elif part.get("type") == "image_url":
                        url = (part.get("image_url") or {}).get("url", "")
                        if url.startswith("data:") and "," in url:
                            ext = "png" if "image/png" in url[:30] else "jpg"
                            f = tmpd / f"img_{len(images) + 1}.{ext}"
                            f.write_bytes(base64.b64decode(url.split(",", 1)[1]))
                            images.append(str(f))
                            texts.append(f"[image {len(images)} attached]")
                content = "\n".join(texts)
            blocks.append(f"[{str(msg.get('role', 'user')).upper()}]\n{content}")
        out_file = tmpd / "last.txt"
        work = tmpd / "work"
        work.mkdir()
        cmd = ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only",
               "-m", model[len("codex-"):], "-c", f'model_reasoning_effort="{CODEX_EFFORT}"',
               "-c", "mcp_servers.node_repl.enabled=false", "--disable", "plugins",
               "-C", str(work), "-o", str(out_file)]
        for img in images:
            cmd += ["-i", img]
        cmd.append("-")
        proc = subprocess.run(cmd, input="\n\n".join(blocks), capture_output=True, text=True, timeout=timeout)
        log = proc.stdout + proc.stderr
        if "usage limit" in log.lower():
            raise RuntimeError("codex usage limit reached")
        text = out_file.read_text(encoding="utf-8").strip() if out_file.exists() else ""
        m = re.search(r"tokens used\s*\n\s*([\d,]+)", log)
        total = int(m.group(1).replace(",", "")) if m else 0
        if proc.returncode != 0 and not text:
            raise RuntimeError(f"codex exec failed ({proc.returncode}): {log[-500:]}")
        return text, {"total_tokens": total, "prompt_tokens": 0, "completion_tokens": total}


def is_agy_model(model: str) -> bool:
    """`agy-<模型名>`：通过本机 Antigravity CLI（Google 账号登录）调用，例如 agy-gemini-4-carbon-medium。"""
    return model.lower().startswith("agy-")


def _agy_chat(messages: list[dict[str, Any]], model: str, timeout: int) -> tuple[str, dict[str, Any]]:
    """用 `agy -p` 调用一次。它的消息只能放文字，所以图片存进空工作目录，让模型用 read_file 打开。
    事件流里核对每张图都真的打开过，且没有用别的工具；否则这次回答作废。"""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="agy_llm_") as tmp:
        work = Path(tmp).resolve()
        images: list[str] = []
        blocks = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                texts = []
                for part in content:
                    if part.get("type") == "text":
                        texts.append(part.get("text", ""))
                    elif part.get("type") == "image_url":
                        url = (part.get("image_url") or {}).get("url", "")
                        if not url.startswith("data:") or "," not in url:
                            raise ValueError("agy takes images as data URLs only")
                        name = f"image_{len(images) + 1:02d}." + ("png" if "image/png" in url[:30] else "jpg")
                        (work / name).write_bytes(base64.b64decode(url.split(",", 1)[1]))
                        images.append(name)
                        texts.append(f"[{name}]")
                content = "\n".join(texts)
            blocks.append(f"[{str(msg.get('role', 'user')).upper()}]\n{content}")
        rule = "You are being used as a plain language model inside an automated pipeline. "
        if images:
            rule += ("The images of this request are files in the current directory: " + ", ".join(images) +
                     ". Open every one of them with your file viewing tool before answering. Use no other tool. ")
        else:
            rule += "Use no tools. "
        rule += "Answer directly in your final message, in the output format asked for below."
        settings = {"allowNonWorkspaceAccess": False, "permissions": {"allow": []}}
        cmd = ["agy", "-p", "\n\n".join([rule, *blocks]), "--model", model[len("agy-"):],
               "--output-format", "stream-json", "--sandbox", "--disable-slash-commands", "--no-server",
               "--settings", json.dumps(settings)]
        proc = subprocess.run(cmd, cwd=work, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
        opened, others, result = set(), set(), {}
        for line in proc.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            step = event.get("step_update") or {}
            if event.get("event") == "result":
                result = event.get("result") or {}
            elif step.get("step_type") == "tool" and step.get("state") == "DONE":
                info = step.get("tool_info") or {}
                if step.get("tool_name") != "read_file":
                    others.add(str(step.get("tool_name")))
                elif not info.get("error"):
                    opened.add(Path(str((info.get("parameters") or {}).get("Path", ""))).name)
        text = str(result.get("response") or "").strip()
        if result.get("status") != "SUCCESS" or not text:
            raise RuntimeError(f"agy failed ({proc.returncode}): {result.get('error') or proc.stderr[-400:]}")
        if others:
            raise RuntimeError(f"agy used other tools: {sorted(others)}")
        missing = [name for name in images if name not in opened]
        if missing:
            raise RuntimeError(f"agy did not open {missing}")
        used = result.get("usage") or {}
        return text, {"total_tokens": used.get("total_tokens", 0), "prompt_tokens": used.get("input_tokens", 0),
                      "completion_tokens": used.get("output_tokens", 0),
                      "completion_tokens_details": {"reasoning_tokens": used.get("thinking_tokens", 0)}}


def chat_completion_ex(
    messages: list[dict[str, Any]],
    *,
    model: str = "gpt-4.1",
    temperature: float = 0.4,
    json_mode: bool = False,
    max_tokens: int = 4096,
    retries: int = 3,
    timeout: int = 300,
    tag: str = "untagged",
    meta: Optional[dict[str, Any]] = None,
) -> tuple[str, bool]:
    """调用模型，返回 (文本, 是否被 max_tokens 截断)。meta 只写进调用记录（镜头号、第几次尝试等），不发给模型。"""
    if is_codex_model(model) or is_agy_model(model):
        client = _codex_chat if is_codex_model(model) else _agy_chat
        last: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                content, usage = client(messages, model, timeout=max(timeout, 1800))
            except Exception as exc:  # noqa: BLE001
                if "usage limit" in str(exc):
                    raise
                last = exc
                time.sleep(min(2 ** attempt, 15))
                continue
            content = _strip_think_tags(content)
            if not content:
                last = RuntimeError("empty reply")
                continue
            _record_usage(usage, False, tag)
            print(f"    [{model} usage] total={usage['total_tokens']}", flush=True)
            _log_call({"tag": tag, "meta": meta or {}, "model": model, "temperature": None,
                       "truncated": False, "usage": usage, "reply": content}, messages)
            return content, False
        raise RuntimeError(f"{model} failed after {retries} retries: {last}")
    base_url, api_key = load_api_key(model)
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    is_minimax = model.lower().startswith("minimax")
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": max(0.01, min(1.0, temperature)) if is_minimax else temperature,
        "max_tokens": max(max_tokens, 24576) if is_minimax else max_tokens,
    }
    is_local = is_local_model(model)
    if is_deepseek_model(model):  # 思考也计入 max_tokens，给足余量；生成时间长，放宽超时
        payload["max_tokens"] = max(max_tokens, 65536)
        timeout = max(timeout, 1800)
    if is_minimax:
        payload["reasoning_effort"] = "low"
    if is_local:
        # 小模型默认关闭思考：思考 token 也计入 max_tokens，容易把正文挤掉。LOCAL_LLM_THINKING=1 可打开。
        thinking = os.environ.get("LOCAL_LLM_THINKING", "0") == "1"
        payload["chat_template_kwargs"] = {"enable_thinking": thinking}
        payload["top_p"] = 0.95
    if json_mode and not is_minimax:
        payload["response_format"] = {"type": "json_object"}

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            last_err = exc
            time.sleep(min(2 ** attempt, 15))
            continue

        if resp.status_code in (429, 500, 502, 503, 504):
            last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            time.sleep(min(2 ** attempt, 15))
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"API error {resp.status_code} ({model}): {resp.text[:500]}")

        try:
            data = resp.json()
            choice = data["choices"][0]
        except (ValueError, KeyError, IndexError, TypeError):
            # 部分网关在限流或内部出错时仍返回 200，但正文里没有 choices
            last_err = RuntimeError(f"HTTP 200 without choices: {resp.text[:300]}")
            time.sleep(min(2 ** attempt, 15))
            continue

        usage = data.get("usage") or {}
        truncated = choice.get("finish_reason") == "length"
        _record_usage(usage, truncated, tag)
        if is_local and usage:
            print(
                f"    [{model} usage] prompt={usage.get('prompt_tokens')} "
                f"completion={usage.get('completion_tokens')}" + (" [TRUNCATED]" if truncated else ""),
                flush=True,
            )
        if is_minimax and usage:
            rt = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            print(
                f"    [MiniMax-M4 usage] prompt={usage.get('prompt_tokens')} "
                f"completion={usage.get('completion_tokens')} (reasoning={rt})"
                + (" [TRUNCATED]" if truncated else ""),
                flush=True,
            )

        content = _strip_think_tags((choice.get("message") or {}).get("content") or "")
        if not content:
            # 推理把额度用光或服务端异常时正文为空，重试而不是把空串交给下游
            last_err = RuntimeError(
                f"empty completion (finish_reason={choice.get('finish_reason')})"
            )
            time.sleep(min(2 ** attempt, 15))
            continue
        _log_call(
            {"tag": tag, "meta": meta or {}, "model": model, "temperature": payload["temperature"],
             "truncated": truncated, "usage": usage, "reply": content,
             "reasoning": (choice.get("message") or {}).get("reasoning_content") or (choice.get("message") or {}).get("reasoning") or ""},
            messages,
        )
        return content, truncated

    raise RuntimeError(f"API failed after {retries} retries ({model}): {last_err}")


def extract_json_object(raw: str) -> dict[str, Any]:
    """从模型回复里取出 JSON 对象：依次尝试整段、```json 代码块、首个 { 到末个 }。"""
    candidates = [raw.strip()]
    m = re.search(r"```(?:json)?\s*\n(.*?)```", raw, re.DOTALL)
    if m:
        candidates.append(m.group(1).strip())
    lo, hi = raw.find("{"), raw.rfind("}")
    if 0 <= lo < hi:
        candidates.append(raw[lo : hi + 1])

    last_err: Optional[Exception] = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except ValueError as exc:
            last_err = exc
            continue
        if isinstance(obj, dict):
            return obj
        last_err = ValueError("top-level JSON value is not an object")
    raise ValueError(f"reply is not a valid JSON object: {last_err}")


def chat_json(
    messages: list[dict[str, Any]],
    *,
    model: str = "gpt-4.1",
    temperature: float = 0.3,
    max_tokens: int = 4096,
    tag: str = "untagged",
    meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """返回解析后的 JSON 对象；解析失败抛 ValueError（截断时在消息里注明）。"""
    raw, truncated = chat_completion_ex(
        messages,
        model=model,
        temperature=temperature,
        json_mode=True,
        max_tokens=max_tokens,
        tag=tag,
        meta=meta,
    )
    try:
        return extract_json_object(raw)
    except ValueError as exc:
        if truncated:
            raise ValueError(f"output truncated by max_tokens ({exc})") from exc
        raise
