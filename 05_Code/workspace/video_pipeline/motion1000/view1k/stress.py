"""Non-persistent GPU checks for long legacy samples and short multimodal updates."""

import argparse
import json
import math
from pathlib import Path

import torch
from encode_v3 import encode
from lowmem import objective
from model import load
from qwen_check import inspect, log, require


def check_long(model, proc, row):
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    x, start = encode(row, proc)
    details = inspect(row, x, start, proc.tokenizer, historical=True)
    loss = objective(model, x, start)
    require(torch.isfinite(loss).item(), "Non-finite long-sequence loss")
    loss.backward()
    params = [p for p in model.parameters() if p.requires_grad]
    require(all(p.grad is not None for p in params), "Missing gradient")
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    require(norm > 0, "No gradient")
    model.zero_grad(set_to_none=True)
    return {
        **details,
        "loss": loss.item(),
        "grad_norm": norm,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }


@torch.no_grad()
def evaluate(model, examples):
    model.eval()
    scores = []
    for details, x, start in examples:
        loss, cot, action = objective(model, x, start, split=details["cot"])
        fields = {"loss": loss.item(), "cot_loss": cot.item(), "post_cot_loss": action.item()}
        require(all(math.isfinite(v) for v in fields.values()), "Non-finite diagnostic")
        scores.append({**details, **fields})
    model.train()
    return scores


def diagnostic(model, proc, rows, steps):
    examples = []
    for row in rows:
        x, start = encode(row, proc)
        details = inspect(row, x, start, proc.tokenizer)
        examples.append((details, x, start))
    params = [p for p in model.parameters() if p.requires_grad]
    require(
        all("lora_" in n for n, p in model.named_parameters() if p.requires_grad), "Non-LoRA parameter"
    )
    opt = torch.optim.AdamW(params, lr=8e-5, weight_decay=0.01, fused=True)
    report = [{"step": 0, "examples": evaluate(model, examples)}]
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        for _, x, start in examples:
            loss = objective(model, x, start)
            require(torch.isfinite(loss).item(), "Non-finite training loss")
            (loss / len(examples)).backward()
            del loss
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
        require(norm > 0 and math.isfinite(norm), "Zero or invalid gradient")
        opt.step()
        scores = evaluate(model, examples)
        report.append({"step": step, "grad_norm": norm, "examples": scores})
        log(phase="fit_check", step=step, grad=norm, nll=[x["loss"] for x in scores])
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--long", type=Path)
    ap.add_argument("--examples", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--steps", type=int, choices=range(1, 6), default=3)
    opt = ap.parse_args()
    torch.manual_seed(1217)
    torch.set_num_threads(2)
    require(torch.cuda.mem_get_info()[0] > 32 * 2**30 and torch.cuda.is_bf16_supported(), "Busy GPU")
    model, proc = load()
    report = {"device": torch.cuda.get_device_name(), "checkpoint_saved": False, "long": []}
    if opt.long:
        for row in map(json.loads, opt.long.read_text().splitlines()):
            result = check_long(model, proc, row)
            report["long"].append(result)
            log(phase="long", **result)
            torch.cuda.empty_cache()
    rows = list(map(json.loads, opt.examples.read_text().splitlines()))
    sample = []
    for kind in ("write", "view", "edit", "finish"):
        group = [r for r in rows if r["kind"] == kind]
        if group:
            sample.append(max(group, key=lambda r: (len(r["images"]), r["target_tokens"])))
    require(sample, "No new samples to test")
    report["in_sample_only"] = diagnostic(model, proc, sample, opt.steps)
    opt.report.write_text(json.dumps(report, indent=2))
    log(phase="passed", rows=len(sample), steps=opt.steps, saved_model=False)


if __name__ == "__main__":
    main()
