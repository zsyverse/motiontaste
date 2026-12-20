"""Paired next-action test for the 24/8 split. No model answer is part of the input.

Run one model per GPU from the diagnostic pack with the original trainer on
PYTHONPATH. Store the action and token counts, never the generated reasoning.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

# Match the trainer's local Qwen3.5 gated-delta kernel registration.
from model import base
from peft import PeftModel
from PIL import Image
from qwen_check import EXPECTED, log, require
from transformers import (
    AutoProcessor,
    GenerationConfig,
    Qwen3_5ForConditionalGeneration,
)

BUDGETS = {"plan_only": 4096, "segment": 8192, "repair": 3072, "finish": 1536}


def read_rows():
    data = Path("data")
    split = json.loads((data / "split.json").read_text())
    require(len(split["val"]) == 8 and len(split["train"]) == 24, "Only use the diagnostic split")
    verified = json.loads((data / "verified.json").read_text())["splits"]["val"]
    val = (data / "agent_val.jsonl").read_bytes()
    require(hashlib.sha256(val).hexdigest() == verified["sha256"], "Wrong validation file")
    records = []
    for line in val.splitlines():
        row = json.loads(line)
        require(row["task"] in split["val"] and row["task"] not in split["train"], "Split mismatch")
        require(row["prompt"].endswith("<think>\n"), "The model must generate its own reasoning")
        records.append(
            {
                "prompt": row["prompt"],
                "task": row["task"],
                "step": row["step"],
                "images": row["images"],
                "prefix": row["n"] - row["target_tokens"],
                "stage": row["stage"],
            }
        )
    require(len(records) == verified["rows"], "Wrong diagnostic subset")
    return records


def encode(records, proc):
    images = []
    for row in records:
        for name in row["images"]:
            require(name == Path(name).name, "Image name")
            with Image.open(Path("pack/images") / name) as im:
                images.append(im.convert("RGB"))
    args = {
        "text": [r["prompt"] for r in records],
        "return_tensors": "pt",
        "padding": True,
        "add_special_tokens": False,
    }
    if images:
        args["images"] = images
    batch = proc(**args)
    lengths = batch.attention_mask.sum(-1).tolist()
    require(lengths == [r["prefix"] for r in records], "Prefix length differs from training")
    require(bool(batch.attention_mask[:, -1].all()), "Expected left padding")
    if images:
        batch["mm_token_type_ids"] = (batch.input_ids == 248056).int()
        require(len(batch["image_grid_thw"]) == len(images), "Wrong vision image count")
    return batch.to("cuda")


def action(row, tokens, tok, cap):
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    end = tok.convert_tokens_to_ids("</think>")
    stopped = eos in tokens
    seq = tokens[: tokens.index(eos)] if stopped else tokens
    closed = seq.count(end) == 1
    index = seq.index(end) if closed else len(seq)
    content = tok.decode(seq[index + 1 :], skip_special_tokens=False) if closed else ""
    thought = closed and bool(tok.decode(seq[:index], skip_special_tokens=True).strip())
    return {
        "task": row["task"],
        "step": row["step"],
        "images": len(row["images"]),
        "prefix": row["prefix"],
        "budget": cap,
        "tokens": len(seq) + int(stopped),
        "stopped": stopped,
        "thinking": thought,
        "cot": index if closed else None,
        "action": content,
    }


@torch.inference_mode()
def predict(opts):
    require(torch.cuda.device_count() == 1, "Set CUDA_VISIBLE_DEVICES to one GPU for each run")
    require(torch.cuda.mem_get_info()[0] > 32 * 1024**3, "GPU is busy")
    for name, digest in EXPECTED.items():
        require(hashlib.sha256((Path(base) / name).read_bytes()).hexdigest() == digest, name)
    rows = read_rows()
    opts.out.mkdir(exist_ok=True)
    proc = AutoProcessor.from_pretrained(base, local_files_only=True)
    tok = proc.tokenizer
    tok.padding_side = "left"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=True,
    )
    require(not getattr(model, "is_quantized", False), "Expected BF16")
    if opts.adapter:
        model = PeftModel.from_pretrained(
            model, opts.adapter, is_trainable=False, local_files_only=True
        )
    model.eval()
    model.config.use_cache = True
    log(
        phase="start",
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        lora=bool(opts.adapter),
        rows=len(rows),
    )
    for stage, cap in BUDGETS.items():
        cohort = sorted([r for r in rows if r["stage"] == stage], key=lambda r: r["prefix"])
        for start in range(0, len(cohort), opts.batch):
            group = cohort[start : start + opts.batch]
            path = opts.out / f"{stage}-{start:02}.json"
            if opts.retry_batch:
                if path.stem != opts.retry_batch:
                    continue
                cap = 12288
            if path.exists():
                continue
            encoded = encode(group, proc)
            require(encoded.input_ids.size(1) + cap <= 49152, "Over context")
            conf = GenerationConfig(
                do_sample=False,
                max_new_tokens=cap,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"),
            )
            then = time.monotonic()
            result = model.generate(**encoded, generation_config=conf)
            suffix = result[:, encoded.input_ids.size(1) :].tolist()
            actions = [action(row, text, tok, cap) for row, text in zip(group, suffix, strict=True)]
            pending = path.with_suffix(".tmp")
            pending.write_text(json.dumps(actions, ensure_ascii=False))
            pending.replace(path)
            log(
                stage=stage,
                batch=start,
                elapsed_s=round(time.monotonic() - then, 2),
                tokens=[a["tokens"] for a in actions],
                stop=[a["stopped"] for a in actions],
                peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
            del result, encoded
    total = sum(len(json.loads(p.read_text())) for p in opts.out.glob("*.json"))
    if opts.retry_batch:
        require(
            (opts.out / (opts.retry_batch + ".json")).is_file() and 0 < total <= opts.batch,
            "Retry must be a single batch in a separate directory",
        )
    else:
        require(total == len(rows), "Incomplete generated actions")
    log(phase="done", count=total)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument(
        "--retry-batch", help="Repeat exactly one batch with the teacher's 12,288-token limit"
    )
    ap.add_argument("--batch", type=int, default=2, choices=(1, 2, 3, 4))
    ap.add_argument("out", type=Path)
    predict(ap.parse_args())
