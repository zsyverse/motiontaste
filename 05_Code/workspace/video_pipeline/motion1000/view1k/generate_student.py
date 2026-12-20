"""Run a single local Qwen model over private, framed SSH input. No model service."""

import argparse
import base64
import gzip
import hashlib
import io
import json
import os
import time
from pathlib import Path

import torch
from encode_full import CONTEXT, digest, processor, read, require
from model import base
from peft import PeftModel
from PIL import Image
from stream_io import emit, progress, take
from transformers import GenerationConfig, Qwen3_5ForConditionalGeneration

STREAM = os.environ.get("MOTION_STREAM") == "1"
PROBE = os.environ.get("MOTION_PROBE_WRITE") == "1"


def load_student(variant):
    gpu = "4" if variant == "base" or Path("train/handoff.json").is_file() else "7"
    if os.environ.get("MT_SLURM_SINGLE") == "1" and os.environ.get("SLURM_JOB_ID"):
        gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == gpu and torch.cuda.device_count() == 1, "Wrong device"
    )
    proc = processor()
    proc.tokenizer.padding_side = "left"
    if STREAM:
        from host_stream import load_cpu, stream_budget

        stream_budget(0)
        model = load_cpu()
    else:
        require(torch.cuda.mem_get_info()[0] > 32 * 1024**3, "GPU busy")
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            base,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
        )
    require(not getattr(model, "is_quantized", False), "Expected a BF16 base")
    if variant == "lora":
        adapter = Path("train/adapter")
        require(
            digest(adapter / "adapter_model.safetensors")
            == read(Path("train/complete.json"))["adapter_sha256"],
            "Changed adapter",
        )
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False)
    model.eval()
    model.config.use_cache = True
    manager = None
    if STREAM:
        from inference_memory import Residency

        manager = Residency(model)
    return model, proc, manager


@torch.inference_mode()
def generate(group, cache, proc, model, manager):
    tok = proc.tokenizer
    args = {
        "text": [x["text"] for x in group],
        "return_tensors": "pt",
        "padding": True,
        "add_special_tokens": False,
    }
    images = [cache[name] for r in group for name in r["images"]]
    if images:
        args["images"] = images
    data = proc(**args)
    lengths = data.attention_mask.sum(-1).tolist()
    width = data.input_ids.size(1)
    limit = min(group[0]["cap"], CONTEXT - width)
    require(all(x["cap"] == group[0]["cap"] for x in group), "Mixed budgets")
    if len(group) > 1 and (len(group) * width > 32000 or limit < group[0]["cap"]):
        return None
    if limit <= 0:
        return [
            {"task": r["task"], "input": n, "text": "", "stopped": False, "output": 0, "cot": None}
            for r, n in zip(group, lengths, strict=True)
        ]
    if images:
        require(len(data.image_grid_thw) == len(images), "Image count mismatch")
        data["mm_token_type_ids"] = (data.input_ids == 248056).int()
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    close = tok.convert_tokens_to_ids("</think>")
    conf = GenerationConfig(
        do_sample=False,
        repetition_penalty=1.03,
        max_new_tokens=limit,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=eos,
    )
    start = time.monotonic()
    progress(phase="decoding", prefix_lengths=lengths, images=len(images), limit=limit)
    options = {}
    if manager:
        from inference_memory import DecodeProgress

        manager.prefill()
        options["logits_processor"] = [DecodeProgress(start, manager)]
    if PROBE:
        from thought_cap import ThoughtCap

        cap = ThoughtCap(width, close, eos)
        options.setdefault("logits_processor", []).append(cap)
    output = model.generate(**data.to("cuda"), generation_config=conf, **options)
    replies = []
    for item, n, seq in zip(group, lengths, output[:, width:].tolist(), strict=True):
        stopped = eos in seq
        seq = seq[: seq.index(eos)] if stopped else seq
        replies.append(
            {
                "task": item["task"],
                "input": n,
                "stopped": stopped,
                "output": len(seq) + int(stopped),
                "cot": seq.index(close) if close in seq else None,
                "text": tok.decode(seq, skip_special_tokens=False) if stopped else "",
            }
        )
        if PROBE:
            replies[-1]["forced"] = len(replies) - 1 in cap.forced
    progress(
        phase="decoded",
        lengths=[r["output"] for r in replies],
        seconds=round(time.monotonic() - start, 1),
    )
    return replies


def decode(group, cache, proc, model, manager, archive):
    # Cache only complete deterministic batches. A resumed renderer must present
    # exactly the same prefixes, frame bytes, budgets and model version.
    key = hashlib.sha256(json.dumps(group, sort_keys=True).encode())
    for item in group:
        for name in item["images"]:
            key.update(cache[name].tobytes())
    path = archive / (key.hexdigest() + ".json.gz")
    if path.is_file():
        result = json.loads(gzip.decompress(path.read_bytes()))
        require([r["task"] for r in result] == [r["task"] for r in group], "Invalid batch cache")
        progress(phase="reused", count=len(group))
        return result
    try:
        result = generate(group, cache, proc, model, manager)
    except torch.cuda.OutOfMemoryError:
        if len(group) == 1:
            raise
        result = None
    finally:
        if manager:
            manager.clear()
    if result is None:
        torch.cuda.empty_cache()
        half = len(group) // 2
        require(half > 0, "No valid budget")
        return [
            r
            for sub in (group[:half], group[half:])
            for r in decode(sub, cache, proc, model, manager, archive)
        ]
    temp = path.with_suffix(".partial")
    temp.write_bytes(gzip.compress(json.dumps(result, ensure_ascii=False).encode()))
    temp.replace(path)
    return result


def infer(batch, cache, proc, model, manager, archive):
    for name, value in batch["images"].items():
        with Image.open(io.BytesIO(base64.b64decode(value))) as im:
            cache[name] = im.convert("RGB")
    requests = batch["requests"]
    answers = []
    key = lambda r: (r["cap"], bool(r["images"]))
    for shape in sorted(set(map(key, requests))):
        group = sorted((r for r in requests if key(r) == shape), key=lambda x: len(x["text"]))
        for start in range(0, len(group), 4):
            segment = group[start : start + 4]
            answers.extend(decode(segment, cache, proc, model, manager, archive))
    by_task = {r["task"]: r for r in answers}
    require(len(by_task) == len(requests), "Missing request")
    return {"responses": [by_task[x["task"]] for x in requests]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("variant", choices=("base", "lora"))
    opts = ap.parse_args()
    torch.manual_seed(1217)
    model, proc, manager = load_student(opts.variant)
    cache = {}
    source = Path(__file__).resolve().parent
    signature = hashlib.sha256()
    for file in (
        "generate_student.py",
        "inference_memory.py",
        "host_stream.py",
        "model.py",
        "encode_full.py",
        *(["thought_cap.py"] if PROBE else []),
    ):
        if (source / file).is_file():
            signature.update((source / file).read_bytes())
    signature.update(Path("train/complete.json").read_bytes())
    key = signature.hexdigest()
    archive = Path("evidence") / "decoded" / opts.variant / key
    archive.mkdir(mode=0o700, parents=True, exist_ok=True)
    progress(phase="model_ready", variant=opts.variant)
    while True:
        batch = take()
        if batch["operation"] == "done":
            break
        require(batch["operation"] == "generate", "Unknown operation")
        emit(infer(batch, cache, proc, model, manager, archive))
