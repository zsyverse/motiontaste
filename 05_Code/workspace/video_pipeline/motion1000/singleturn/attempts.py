"""Reconstruct evaluation inputs locally, without loading any student or executing its code."""

import argparse
import json
from pathlib import Path

from harness import context
from posttraining.files import require

from ..view1k.pack import read, rows, sha
from .build import dump
from .prompts import STOP, prompt
from .single_response import content_hash, fingerprint, plan_from

MODELS = ("teacher", "base", "agent", "mixed", "code", "direct")


def student(folder, model, phase, inputs):
    cache = read(folder / model / "generated" / (phase + ".json"))
    pack = folder / "pack"
    questions = read(pack / "questions.json")
    previous = folder.parent / "view1k_20261220/verification/full500"
    source = Path(__file__).resolve().parent
    root = previous if model == "agent" else folder / model
    weight = "base" if model == "base" else read(root / "train/complete.json")["adapter_sha256"]
    sign = {
        "model": model,
        "adapter": weight,
        "questions": sha(pack / "questions.json"),
        "engine": sha(previous / "free_source/student/generate_student.py"),
        "driver": sha(source / "predict_one.py"),
        "contract": sha(source / "single_response.py"),
    }
    cap = questions["protocol"]["max_new_tokens"][phase]
    requests = [{"task": t["task"], "text": text, "images": [], "cap": cap} for t, text in inputs]
    require(
        cache["run"] == sign and cache["stage"] == phase and cache["input"] == fingerprint(requests),
        "Generation binding failed",
    )
    tok = context.resources()[0]
    answers = {}
    for r, (t, text) in zip(cache["answers"], inputs, strict=True):
        require(
            r["i"] == t["i"]
            and r["task"] == t["task"]
            and r["cap"] == cap
            and r["prefix_sha256"] == content_hash(text)
            and r["action_sha256"] == content_hash(r["action"])
            and r["input"] == len(tok.encode(text, add_special_tokens=False).ids)
            and 0 < r["output"] <= cap
            and r["input"] + cap <= 49152
            and (r["stopped"] or r["output"] == cap)
            and (r["cot"] is None or 0 <= r["cot"] < r["output"])
            and (not r["thinking"] or (r["stopped"] and r["cot"] is not None))
            and (not r["action"] or (r["thinking"] and r["stopped"])),
            "Reply or prompt mismatch",
        )
        answers[t["i"]] = r
    require(len(answers) == len(inputs), "Duplicate answer")
    return answers


def teacher(pack, inputs):
    # Reproduce positive controls with no decoding budget. Keep only the visible tool action.
    meta = read(pack / "manifest.json")
    require(sha(pack / "validation.jsonl") == meta["validation"]["sha256"], "Changed references")
    known = {r["ordinal"]: r for r in rows(pack / "validation.jsonl") if r["mode"] == "scene"}
    answers = {}
    for t, text in inputs:
        r = known[t["i"]]
        require(
            r["text"].startswith(text) and r["prefix_sha256"] == content_hash(text), "Different prompt"
        )
        body = r["text"][len(text) :].removesuffix(STOP)
        action = body.partition("</think>")[2]
        a = r["turns"][0]
        answers[t["i"]] = {
            "task": t["task"],
            "i": t["i"],
            "input": r["tokens"] - a["targets"],
            "output": a["targets"] - 1,
            "cot": a["cot"],
            "stopped": True,
            "thinking": True,
            "action": action,
            "prefix_sha256": r["prefix_sha256"],
            "action_sha256": content_hash(action),
            "cap": None,
        }
    return answers


def collect(folder, model, group):
    pack = folder / "pack"
    q = read(pack / "questions.json")
    settings = read(folder / "protocol.json")["generation"]
    require(
        q["protocol"] == settings
        and sha(pack / "trials.json") == read(pack / "manifest.json")["trials_sha256"],
        "Changed protocol",
    )
    idx = settings["briefs" if group == "brief" else "given_plan"]
    cases = [t for t in q["cases"] if t["i"] in idx]
    specs = {r["ordinal"]: r for r in read(pack / "trials.json")}
    require(
        [t["i"] for t in cases] == idx
        and all(specs[t["i"]]["task"]["task_id"] == t["task"] for t in cases),
        "Wrong evaluation set",
    )
    plans = {}
    source = None
    if group == "given":
        require(model != "direct", "Direct mode does not receive plans")
        source = "teacher"
        inputs = [(t, t["given_plan"]) for t in cases]
        answers = (
            teacher(pack, inputs)
            if model == "teacher"
            else student(folder, model, "given_plan", inputs)
        )
    elif model == "direct":
        answers = student(folder, model, "direct", [(t, t["direct"]) for t in cases])
    else:
        require(model != "teacher", "No teacher planning for briefs")
        source = "mixed" if model == "code" else model
        plans = student(folder, source, "plan", [(t, t["plan"]) for t in cases])
        inputs = []
        for t in cases:
            plan = plan_from(plans[t["i"]])
            if plan is not None:
                text = plan.join(t["scene"])
                require(
                    text == prompt(specs[t["i"]]["task"], "scene", plan), "Different plan or prompt"
                )
                inputs.append((t, text))
        answers = student(folder, model, "scene", inputs)
    pending = []
    for t in cases:
        i = t["i"]
        spec = specs[i]
        require((group == "given") == ("plan" in spec), "Unexpected supplied plan")
        pending.append(
            {
                "i": i,
                "task": spec["task"],
                "plan": spec.get("plan"),
                "planner": plans.get(i),
                "reply": answers.get(i),
            }
        )
    return {
        "model": model,
        "group": group,
        "planner": source,
        "questions": sha(pack / "questions.json"),
        "cases": pending,
    }


def save(folder, model, group):
    batch = collect(folder, model, group)
    dest = folder / "attempts"
    dest.mkdir(exist_ok=True)
    path = dest / (model + "-" + group + ".json")
    dump(path, json.dumps(batch, ensure_ascii=False, indent=1) + "\n")
    print(path, len(batch["cases"]), sha(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("group", choices=["brief", "given"])
    opts = ap.parse_args()
    save(opts.folder, opts.model, opts.group)
