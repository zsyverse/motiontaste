"""Greedy stateless inference from frozen prompts on JS2. No render feedback enters decoding."""

import argparse
import json
import os
from pathlib import Path

import torch
from encode_full import digest, processor, read, require
from full_model import atomic_json
from generate_student import infer
from host_stream import load_cpu, stream_budget
from inference_memory import Residency
from peft import PeftModel
from single_response import content_hash, fingerprint, plan_from


def setup(model_id):
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "4" and torch.cuda.device_count() == 1, "GPU4 only"
    )
    torch.cuda.set_device(0)
    torch.manual_seed(1217)
    stream_budget(0)
    proc = processor()
    proc.tokenizer.padding_side = "left"
    model = load_cpu()
    weight = "base"
    if model_id != "base":
        root = Path("../full500_stream" if model_id == "agent" else model_id) / "train"
        weight = digest(root / "adapter/adapter_model.safetensors")
        require(weight == read(root / "complete.json")["adapter_sha256"], "Wrong adapter")
        model = PeftModel.from_pretrained(
            model, root / "adapter", local_files_only=True, is_trainable=False
        )
    require(not getattr(model, "is_quantized", False), "Expected BF16 base")
    model.eval()
    model.config.use_cache = True
    return model, proc, Residency(model), weight


def describe(row, request):
    reason, close, action = row["text"].partition("</think>")
    thought = bool(close and reason.strip() and "</think>" not in action)
    text = action if thought and row["stopped"] else ""
    return {k: row[k] for k in ("task", "input", "output", "cot", "stopped")} | {
        "cap": request["cap"],
        "prefix_sha256": content_hash(request["text"]),
        "thinking": thought,
        "action": text,
        "action_sha256": content_hash(text),
    }


def predict(model_id, part):
    folder = Path(model_id) / "generated"
    folder.mkdir(parents=True, exist_ok=True)
    prompts = read(Path("pack/questions.json"))
    config = prompts["protocol"]
    require(config == read(Path("protocol.json"))["generation"], "Tampered evaluation settings")
    require(config["greedy"] and config["repetition_penalty"] == 1.03, "Changed decoding")
    closed = [t for t in prompts["cases"] if t["i"] in config["briefs"]]
    guided = [t for t in prompts["cases"] if t["i"] in config["given_plan"]]
    require(len(closed) == 4 and len(guided) == 6, "Wrong samples")
    model, proc, cache, weight = setup(model_id)
    sign = {
        "model": model_id,
        "adapter": weight,
        "questions": digest(Path("pack/questions.json")),
        "engine": digest(Path("../full500_stream/student12/generate_student.py")),
        "driver": digest(Path(__file__)),
        "contract": digest(Path("single_response.py")),
    }
    archive = folder / "cache" / fingerprint(sign)
    archive.mkdir(parents=True, exist_ok=True)

    def run(kind, cases):
        requests = [
            {"task": t["task"], "text": t[kind], "images": [], "cap": config["max_new_tokens"][kind]}
            for t in cases
        ]
        print(
            json.dumps({"stage": kind, "count": len(cases), "sha256": fingerprint(requests)}),
            flush=True,
        )
        responses = []
        if requests:
            responses = infer({"images": {}, "requests": requests}, {}, proc, model, cache, archive)[
                "responses"
            ]
        answers = []
        for r, q, t in zip(responses, requests, cases, strict=True):
            require(r["task"] == q["task"] == t["task"] and r["output"] <= q["cap"], "Unexpected reply")
            answers.append({"i": t["i"], **describe(r, q)})
        record = {"run": sign, "stage": kind, "input": fingerprint(requests), "answers": answers}
        dest = folder / (kind + ".json")
        if dest.exists():
            require(read(dest) == record, "Changed inference result")
        else:
            atomic_json(dest, record)
        print(
            json.dumps(
                {
                    "finished": kind,
                    "lengths": [r["output"] for r in answers],
                    "stopped": sum(r["stopped"] for r in answers),
                }
            ),
            flush=True,
        )
        return answers

    if part in ("brief", "all"):
        if model_id == "direct":
            run("direct", closed)
        else:
            if model_id == "code":
                prior = read(Path("mixed/generated/plan.json"))
                require(
                    prior["run"]["adapter"] == read(Path("mixed/train/complete.json"))["adapter_sha256"]
                    and prior["run"]["questions"] == sign["questions"],
                    "Unmatched planner",
                )
                plans = prior["answers"]
            else:
                plans = run("plan", closed)
            scenes = []
            for task, row in zip(closed, plans, strict=True):
                require(
                    task["task"] == row["task"] and content_hash(task["plan"]) == row["prefix_sha256"],
                    "Wrong plan source",
                )
                plan = plan_from(row)
                if plan is not None:
                    scenes.append({**task, "scene": plan.join(task["scene"])})
            run("scene", scenes)
    if part in ("given", "all") and model_id != "direct":
        run("given_plan", guided)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=["base", "agent", "mixed", "code", "direct"])
    ap.add_argument("part", choices=["brief", "given", "all"])
    args = ap.parse_args()
    predict(args.model, args.part)
