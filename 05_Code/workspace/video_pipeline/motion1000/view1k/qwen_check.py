"""Check the actual Qwen3.5-9B processor, and optionally take a disposable LoRA step.

Use the trainer's original model.py, lowmem.py and encode_v3.py on PYTHONPATH.
Run from the pack root. No checkpoint is loaded or saved except the base weights.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor

LIMIT = 49152
EXPECTED = {
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "config.json": "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05",
    "model.safetensors.index.json": "26d3539b516be613f39563617cb9d33b3f83d401298125be392c80cefb8f7fe5",
}


def log(**values):
    print(json.dumps(values, ensure_ascii=False), flush=True)


def require(test, message):
    if not test:
        raise ValueError(message)


def cpu_encode(row, proc):
    images = []
    for name in row["images"]:
        require(Path(name).name == name, "Untrusted image path")
        with Image.open(Path("pack/images") / name) as image:
            images.append(image.convert("RGB"))
    args = {"text": [row["prompt"]], "return_tensors": "pt", "add_special_tokens": False}
    if images:
        args.update(images=images)
    encoded = proc(**args)
    answer = proc.tokenizer(row["answer"], add_special_tokens=False, return_tensors="pt").input_ids
    start = encoded.input_ids.size(1)
    x = {"input_ids": torch.cat([encoded.input_ids, answer], dim=1)}
    if images:
        x.update(
            image_grid_thw=encoded.image_grid_thw,
            pixel_values=encoded.pixel_values,
            mm_token_type_ids=(x["input_ids"] == 248056).int(),
        )
    return x, start


def inspect(row, x, start, tok, *, historical=False):
    ids = x["input_ids"][0].tolist()
    count = len(ids)
    target = ids[start:]
    thought, sep, action = row["answer"].partition("\n</think>\n\n")
    end, call, im_end, image_token = [
        tok.convert_tokens_to_ids(s) for s in ("</think>", "<tool_call>", "<|im_end|>", "<|image_pad|>")
    ]
    require(0 < start < count <= LIMIT, "Context outside budget")
    require(
        row["thinking"]
        and row["prompt"].endswith("<think>\n")
        and thought.strip()
        and sep
        and "<tool_call>" in action
        and "</tool_call>" in action,
        "Missing thinking or tool target",
    )
    require(
        len(target) == row["target_tokens"]
        and target == tok.encode(row["answer"], add_special_tokens=False)
        and target.count(end) == 1
        and 0 < target.index(end) == row["cot_count"] < target.index(call)
        and target[-2] == im_end
        and target.count(im_end) == 1,
        "CoT and tool target mismatch",
    )
    require(image_token == 248056 and image_token not in target, "Unexpected image token")
    require(row["prompt"].count("<|image_pad|>") == len(row["images"]), "Image count mismatch")
    has_view = '"name": "view"' in row["prompt"].partition("</tools>")[0]
    require(has_view != historical, "Wrong tool profile")
    patches = ids.count(image_token)
    if row["images"]:
        grid = x["image_grid_thw"].cpu()
        require(grid.shape == (len(row["images"]), 3) and patches > 0, "Vision grid mismatch")
        total = grid.prod(dim=-1).sum().item()
        require(total == x["pixel_values"].size(0) == patches * 4, "Patch count mismatch")
        require(x["mm_token_type_ids"].sum().item() == patches, "Multimodal mask mismatch")
    else:
        require(not patches and "pixel_values" not in x, "Unexpected vision input")
    return {
        "task": row["task"],
        "step": row["step"],
        "kind": row["kind"],
        "stage": row["stage"],
        "length": count,
        "prompt": start,
        "targets": len(target),
        "cot": target.index(end),
        "action": len(target) - target.index(end),
        "images": len(row["images"]),
        "vision_tokens": patches,
    }


def test_gradient(model, proc, examples, sample):
    from encode_v3 import encode
    from lowmem import objective

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    require(named and all("lora_" in n for n, p in named), "Unexpected trainable parameters")
    opt = torch.optim.AdamW([p for _, p in named], lr=8e-5, weight_decay=0.01, fused=True)
    before = {n: p.detach().cpu().clone() for n, p in named}
    opt.zero_grad(set_to_none=True)
    metrics = []
    for idx in sample:
        row = examples[idx]
        x, start = encode(row, proc)
        checked = inspect(row, x, start, proc.tokenizer)
        loss = objective(model, x, start)
        require(torch.isfinite(loss).item(), "Non-finite loss")
        (loss / len(sample)).backward()
        metrics.append({**checked, "nll": loss.item()})
        log(phase="backward", **metrics[-1])
        del x, loss
    require(all(p.grad is not None for n, p in named), "Missing gradient")
    norm = torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0, error_if_nonfinite=True).item()
    require(math.isfinite(norm) and norm > 0, "Invalid gradient norm")
    opt.step()
    delta = max((p.detach().cpu() - before[n]).abs().max().item() for n, p in named)
    require(delta > 0 and math.isfinite(delta), "Weights did not update")
    return {
        "grad_norm": norm,
        "max_update": delta,
        "trainable": sum(p.numel() for _, p in named),
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "examples": metrics,
        "device": torch.cuda.get_device_name(0),
        "dtype": "bfloat16",
        "quantized": False,
        "checkpoint_saved": False,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("examples", type=Path)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--every-kind", action="store_true")
    opts = ap.parse_args()
    torch.manual_seed(1217)
    torch.set_num_threads(2)
    base = Path(os.environ["QWEN_BASE"])
    for name, value in EXPECTED.items():
        require(
            hashlib.sha256((base / name).read_bytes()).hexdigest() == value, "Different base " + name
        )
    log(phase="base_files_ok")
    if opts.gpu:
        from model import load

        require(torch.cuda.is_bf16_supported(), "No BF16 GPU")
        free = torch.cuda.mem_get_info()[0]
        require(free > 32 * 2**30, "Insufficient free GPU memory")
        model, proc = load()
    else:
        proc = AutoProcessor.from_pretrained(base, local_files_only=True)
    log(phase="loaded", processor=type(proc).__name__)
    examples, checks = [], []
    digest = hashlib.sha256()
    with opts.examples.open("rb") as file:
        for line in file:
            digest.update(line)
            row = json.loads(line)
            x, start = cpu_encode(row, proc)
            record = inspect(row, x, start, proc.tokenizer)
            checks.append(record)
            if opts.gpu:
                examples.append(row)
            del x
            if len(checks) % 250 == 0:
                log(checked=len(checks))
    require(checks, "No samples")
    summary = {
        "rows": len(checks),
        "tasks": len({r["task"] for r in checks}),
        "sha256": digest.hexdigest(),
        "peak": max(r["length"] for r in checks),
        "targets": sum(r["targets"] for r in checks),
        "cot": sum(r["cot"] for r in checks),
        "images": sum(r["images"] for r in checks),
        "kinds": sorted({r["kind"] for r in checks}),
    }
    log(phase="encoded", **summary)
    result = {"summary": summary, "checks": checks}
    if opts.gpu:
        take = {max(range(len(checks)), key=lambda i: checks[i][key]) for key in ("length", "targets")}
        if opts.every_kind:
            for kind in summary["kinds"]:
                take.add(
                    max(
                        (i for i, r in enumerate(checks) if r["kind"] == kind),
                        key=lambda i: (checks[i]["images"], checks[i]["length"]),
                    )
                )
        result["lora"] = test_gradient(model, proc, examples, sorted(take))
        log(phase="step_ok", **{k: v for k, v in result["lora"].items() if k != "examples"})
    tmp = opts.report.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(opts.report)
    log(phase="passed")


if __name__ == "__main__":
    main()
