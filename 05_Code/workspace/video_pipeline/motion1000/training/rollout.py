"""Run a local full model on short validation briefs or stop S2 at the first failure."""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from harness import context, short
from harness.results import FAILURES

from ..rl import episode, reward
from .data import CONTEXT, digest, read, records, require, use_encoder, write
from .lineage import artifacts, parent_info
from .processor import check
from .tasks import REPAIR_SHA256, student_tasks


def task_set(data, path, purpose):
    split = "train" if purpose == "repair" else "validation"
    allowed = {t["task_id"]: t for t in student_tasks(data, count=None, split=split)[0]}
    tasks = list(records(path))
    require(tasks and len({t["task_id"] for t in tasks}) == len(tasks), "Empty or duplicate tasks")
    for task in tasks:
        require(task == allowed.get(task["task_id"]), "Changed task or forbidden split")
    return tasks


def folder(root, task):
    # Task IDs are data, never pathname components.
    return root / hashlib.sha256(task["task_id"].encode()).hexdigest()


def template(messages, generation=True):
    return context.resources()[1].render(
        messages=messages,
        tools=episode.TOOLS,
        enable_thinking=True,
        add_generation_prompt=generation,
    )


def pictures(messages):
    return [
        Path(part["image"])
        for m in messages
        if isinstance(m["content"], list)
        for part in m["content"]
        if part["type"] == "image"
    ]


class Policy:
    """Greedy local inference. Teacher weights must share Qwen's tokenizer and tool template."""

    def __init__(self, weights):
        import torch
        from transformers import AutoModelForImageTextToText

        use_encoder()
        import encode_full

        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Expected BF16 CUDA")
        self.processor = encode_full.processor()
        check(weights, self.processor)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                weights, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
            )
            .to("cuda")
            .eval()
        )
        self.end = self.processor.tokenizer.convert_tokens_to_ids(episode.END)

    def __call__(self, messages, limit):
        import torch
        from PIL import Image

        images = []
        for path in pictures(messages):
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        inputs = self.processor(
            text=[template(messages)],
            images=images or None,
            add_special_tokens=False,
            return_tensors="pt",
        )
        n = inputs.input_ids.size(1)
        room = min(CONTEXT - n, limit)
        if room < 1:
            return {"text": "", "output": 0, "stopped": False}
        with torch.inference_mode():
            sequence = self.model.generate(
                **inputs.to(self.model.device),
                do_sample=False,
                max_new_tokens=room,
                eos_token_id=self.end,
                pad_token_id=self.end,
                use_cache=True,
            )
        ids = sequence[0, n:].tolist()
        text = self.processor.tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        return {
            "text": text.removesuffix(episode.END),
            "output": len(ids),
            "stopped": ids[-1] == self.end,
        }


def play(task, directory, policy, *, purpose, parent):
    ep = episode.Episode(task, directory, **episode.BUDGET)
    while not ep.stop:
        messages = episode.conversation(ep.turns, task, directory / "trace")
        ep.observe(policy(messages, ep.cap()))
        if purpose == "repair" and not ep.stop and ep.rows[-1]["verdict"] in FAILURES:
            ep.stop = "first_failure"
    record = ep.record(parent=parent, purpose=purpose, budget=episode.BUDGET)
    gate = reward.gate(task, directory, record)
    return {
        "task": task["task_id"],
        "delivered": gate["delivered"],
        "why": gate["why"],
        "stop": record["stop"],
        "tokens": record["output"],
        "steps": len(record["turns"]),
        "verdicts": [t.get("verdict") for t in record["turns"]],
        "rollout": digest(directory / "rollout.json"),
        "trace": digest(directory / "trace/turns.json"),
    }


def summarize(results):
    failures = recovery = attempts = 0
    for r in results:
        for i, verdict in enumerate(r["verdicts"]):
            attempts += 1
            if verdict in FAILURES:
                failures += 1
                recovery += r["verdicts"][i + 1 : i + 2] == ["accept"]
    return {
        "tasks": len(results),
        "delivered": sum(r["delivered"] for r in results),
        "stops": Counter(r["stop"] for r in results),
        "replies": attempts,
        "output_tokens": sum(r["tokens"] for r in results),
        "explicit_failures": failures,
        "next_accept": recovery,
    }


def identity(args):
    if args.checkpoint:
        run = args.checkpoint
        stage = read(run / "complete.json")["stage"]
        require(
            stage in (("agent",) if args.purpose == "repair" else ("single", "agent", "repair")),
            "Expected a suitable SFT checkpoint",
        )
        info = parent_info(run, stage)
        require(info["method"] == "full", "Expected full weights")
        return run / "model", digest(run / "complete.json")
    require(args.purpose == "validation", "Collect failures from --checkpoint S2")
    weights = args.export or Path(os.environ["QWEN_BASE"])
    files = artifacts(weights)
    return weights, hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("purpose", choices=("repair", "validation"))
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    models = p.add_mutually_exclusive_group()
    models.add_argument("--checkpoint", type=Path, help="A completed SFT run directory")
    models.add_argument(
        "--export", type=Path, help="Full HF export of the GRPO actor for validation"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--run", action="store_true", help="Generate and execute code in the rendering environment"
    )
    args = p.parse_args()
    tasks = task_set(args.data, args.tasks, args.purpose)
    weights, parent = identity(args)
    meta = {
        "purpose": args.purpose,
        "tasks": digest(args.tasks),
        "count": len(tasks),
        "parent": parent,
        "budget": episode.BUDGET,
    }
    if args.purpose == "repair":
        meta["bank_sha256"] = REPAIR_SHA256
    print(json.dumps(meta), flush=True)
    if not args.run:
        return
    out = args.out.resolve()
    if out.exists():
        require(read(out / "config.json") == meta, "Output directory belongs to another run")
    else:
        out.mkdir(parents=True)
        write(out / "config.json", meta)
    policy = None
    results = []
    with short.profile():
        for i, task in enumerate(tasks, 1):
            dest = folder(out, task)
            if not dest.exists():
                if policy is None:
                    policy = Policy(weights)
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    d = Path(temp) / "work"
                    result = play(task, d, policy, purpose=args.purpose, parent=parent)
                    write(d / "metrics.json", result)
                    d.rename(dest)
            result = read(dest / "metrics.json")
            require(
                result["task"] == task["task_id"]
                and digest(dest / "rollout.json") == result["rollout"]
                and digest(dest / "trace/turns.json") == result["trace"],
                "Changed run",
            )
            results.append(result)
            print(i, len(tasks), result["stop"], flush=True)
    summary = summarize(results)
    write(out / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
