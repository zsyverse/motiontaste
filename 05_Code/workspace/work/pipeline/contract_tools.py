"""“Codex 自由写、按格式交”试验的工具：编译规划、检查交付格式。

  python3 contract_tools.py compile <工作区> <目标秒数>   # 校验 video_plan.json，生成 src/theme.ts 和 src/Root.tsx
  python3 contract_tools.py validate <工作区> <目标秒数>  # compile + 检查每段代码文件和导入规则
  python3 contract_tools.py audit <工作区>                # 渲染采样帧，按渲染结果核对文字 + 排版检查，写 out/quality_gate.json
  python3 contract_tools.py export <批次目录> <输出.jsonl> [--include-review]   # 把通过验收的片子导出成训练样本
  （目标秒数和画布不写时从工作区的 contract.json 读）

交付格式（每条样本）：
  video_plan.json            规划（video_pipeline 规划格式，新规则：文字描述位置，不给数值框）
  src/Shared.tsx（可选）      跨段复用的组件，只能导入 react / remotion / ./theme
  src/Segment_<N>.tsx        每个章节段一个文件，export const SegmentScene: React.FC；第 0 帧 = 本段开头
                             只能导入 react、remotion、@remotion/*、./theme、./Shared、./Segment_<N-1>
  src/theme.ts、src/Root.tsx 由本工具按规划生成，不要手改
"""
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(os.environ.get("VIDEO_PIPELINE_ROOT") or Path(__file__).resolve().parents[2] / "video_pipeline")))
from pipeline.contract import (  # noqa: E402  提示词、校验、验收都在 video_pipeline/pipeline/contract.py（推理流水线共用）
    audit, build_segment_messages, build_shared_messages, compile_plan, contract_of, format_gate, validate, workspace_media,
)
from pipeline.planner_v1 import PLANNER_SYSTEM_PROMPT, build_planner_user_input  # noqa: E402


def _image_part(root: Path, rel: str) -> dict:
    import base64
    f = root / rel
    mime = "image/png" if f.suffix.lower() == ".png" else "image/jpeg"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(f.read_bytes()).decode()}"}}


def to_openai(messages: list[dict], root: Path, tools: list[dict] | None = None) -> dict:
    """转成 Qwen 训练用的函数调用格式：tool_calls 带 type=function，arguments 是对象（Qwen3.5 的模板逐项读取，
    OpenAI 接口则要求 JSON 字符串，喂 OpenAI 时要 json.dumps）；图片嵌成 data URI。
    Qwen 的对话模板（tokenizer.apply_chat_template(messages, tools=tools)）直接吃这个格式。"""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{"id": tc["id"], "type": "function",
                                "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                               for tc in m["tool_calls"]]
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for p in c:
                if p.get("type") == "image":
                    parts.append(_image_part(root, p["file"]))
                else:
                    parts.append(p)
            if m["role"] == "tool" and all(p.get("type") == "image_url" for p in parts):
                parts = [{"type": "text", "text": f"{len(parts)} frame(s):"}] + parts
            m["content"] = parts
        out.append(m)
    res = {"messages": out}
    if tools:
        res["tools"] = [{"type": "function", "function": t} for t in tools]
    return res


def export(batch: Path, out_path: Path, include_review: bool = False) -> None:
    keep = {"accept", "review"} if include_review else {"accept"}
    rows, summary, videos = [], [], {}
    for ws in sorted(p for p in batch.iterdir() if (p / "contract.json").exists()):
        gate = json.loads((ws / "out/quality_gate.json").read_text()) if (ws / "out/quality_gate.json").exists() else {"verdict": "unchecked"}
        summary.append(f"{ws.name}: {gate['verdict']}")
        if gate["verdict"] not in keep:
            continue
        target, w, h = contract_of(ws)
        run = json.loads((ws / "run_summary.json").read_text())
        prompt = run["prompt"]
        videos[ws.name] = {"task": ws.name, "batch": batch.name, "verdict": gate["verdict"], "teacher": run.get("model"),
                           "prompt": prompt, "canvas": {"width": w, "height": h, "fps": 30, "duration_s": target}}
        plan_raw = (ws / "video_plan.json").read_text()
        plan = json.loads((ws / "video_plan.normalized.json").read_text())
        theme = (ws / "src/theme.ts").read_text()
        shared = (ws / "src/Shared.tsx").read_text() if (ws / "src/Shared.tsx").exists() else ""
        base = {"task": ws.name, "batch": batch.name, "verdict": gate["verdict"]}
        media = workspace_media(ws)  # 题目自带的图片（I2V）；纯文字题目为空，下面的输入和原来一样
        if media:
            videos[ws.name]["assets"] = media
            user = [{"type": "text", "text": build_planner_user_input(prompt, task_mode="I2V", width=w, height=h, fps=30,
                                                                      target_duration_s=int(round(target)), media_assets=media)}]
            user += [_image_part(ws / "public", m["sandbox_path"]) for m in media]
        else:
            user = build_planner_user_input(prompt, width=w, height=h, fps=30, target_duration_s=int(round(target)))
        rows.append({**base, "type": "plan", "messages": [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT}, {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(json.loads(plan_raw), ensure_ascii=False)}]})
        plan_obj = json.loads(plan_raw)
        if shared:
            rows.append({**base, "type": "shared", "messages": build_shared_messages(plan_obj, theme)
                         + [{"role": "assistant", "content": shared}]})
        prev = ""
        for i, seg in enumerate(plan["segments"]):
            code = (ws / f"src/Segment_{i + 1}.tsx").read_text()
            rows.append({**base, "type": "segment", "segment": seg["segment_id"],
                         "messages": build_segment_messages(plan_obj, plan, i, theme, shared, prev)
                         + [{"role": "assistant", "content": code}]})
            prev = code
        # 智能体轨迹和修改样本（来自 trajectory_tools.py 的转换；转换不合格的不导出）
        info_p, agent_p = ws / "trace/info.json", ws / "trace/agent.json"
        if info_p.exists() and agent_p.exists():
            info = json.loads(info_p.read_text())
            cs_p = ws / "trace/convert_stats.json"
            cs = json.loads(cs_p.read_text()) if cs_p.exists() else {}
            if cs.get("view_calls", 0) > cs.get("view_calls_recovered", 0):
                # Codex 看过的图有找不回的：轨迹里会出现“没看到什么就改”，整条智能体轨迹不导出（修改样本已按触发原因单独过滤）
                info.setdefault("exclusions", []).append("missing_observation")
            if not info.get("exclusions"):
                agent = json.loads(agent_p.read_text())
                rows.append({**base, "type": "agent", **to_openai(agent["messages"], ws / "trace", agent["tools"])})
                for line in (ws / "trace/revise_samples.jsonl").read_text().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        rows.append({**base, "type": "revise", "trigger": r.get("trigger"), **to_openai(r["messages"], ws / "trace")})
            if info.get("exclusions"):
                summary[-1] += f" (agent trajectory excluded: {', '.join(info['exclusions'])})"
                for line in (ws / "trace/revise_samples.jsonl").read_text().splitlines():
                    if line.strip() and "conversion_mismatch" not in info["exclusions"] and "execution_failed" not in info["exclusions"]:
                        r = json.loads(line)
                        rows.append({**base, "type": "revise", "trigger": r.get("trigger"), **to_openai(r["messages"], ws / "trace")})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    # 同一条视频的样本放在一起的版本（一行一条视频）：按视频划分训练 / 验证集用这个，训练时再打散混训
    grouped = out_path.with_name(out_path.stem + "_by_video.jsonl")
    with grouped.open("w") as f:
        for task, v in videos.items():
            f.write(json.dumps({**v, "samples": [r for r in rows if r["task"] == task]}, ensure_ascii=False) + "\n")
    print("\n".join(summary))
    print(f"{len(videos)} videos -> {grouped}")
    counts = ", ".join(f"{t}: {sum(r['type'] == t for r in rows)}" for t in ("plan", "shared", "segment", "revise", "agent"))
    print(f"{len(rows)} samples ({counts}) -> {out_path}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "export":
        export(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), "--include-review" in sys.argv)
        sys.exit(0)
    ws = Path(sys.argv[2]).resolve()
    if cmd == "audit":
        g = audit(ws)
        print(format_gate(g))
        sys.exit(0 if g["verdict"] != "reject" else 1)
    if len(sys.argv) > 3:
        target = float(sys.argv[3])
        w, h = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (1920, 1080)
    else:
        target, w, h = contract_of(ws)
    errs = compile_plan(ws, target, w, h)[1] if cmd == "compile" else validate(ws, target, w, h)
    if errs:
        print("FAILED:\n" + "\n".join(f"- {e}" for e in errs))
        sys.exit(1)
    print("OK" if cmd == "validate" else "OK: src/theme.ts and src/Root.tsx generated from video_plan.json")
