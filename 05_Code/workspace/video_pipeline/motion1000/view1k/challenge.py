"""Independent first code writes given only the brief, accepted plan and tool feedback."""

import base64

from harness import short
from posttraining.files import require

from .episodes import HEADER
from .generate import atomic, queue
from .pack import read, rows, sha
from .score_actions import inspect
from .stream_io import emit, progress, take

# These indices were committed before evaluating either model.
CLOSED = (501, 502, 503, 504)
WRITES = (507, 509, 512, 513, 517, 525)
BUDGET = 8192


def prefix(episode):
    plan, answer = episode["turns"][:2]
    require(
        plan.get("stage") == "plan_only"
        and plan.get("files") == ["video_plan.json"]
        and plan["verdict"] == "partial"
        and plan["ignore"] in (None, "long")  # Context only, exactly as in full-sequence SFT.
        and not answer["ignore"]
        and answer["kind"] == "write"
        and answer.get("stage") == "segment"
        and answer["step"] == 2,
        "Expected a clean first code write after a plan",
    )
    parts = episode["text"].split(HEADER)
    require(len(parts) == 1 + len(episode["turns"]), "Wrong number of assistant replies")
    text = HEADER.join(parts[:2]) + HEADER
    require(text.count("<|im_end|>") >= 4 and text.endswith(HEADER), "Incomplete prefix")
    return {
        "task": episode["task"],
        "text": text,
        "images": episode["images"][: text.count("<|image_pad|>")],
        "cap": BUDGET,
    }


def load_cases(root, closed, calibrated=False):
    folder = root / "packs/episodes/full-0501-0550"
    manifest = read(folder / "manifest.json")
    require(sha(folder / "episodes.jsonl") == manifest["episodes_sha256"], "Episode checksum")
    episodes = list(rows(folder / "episodes.jsonl"))
    require(
        len(episodes) == 50
        and manifest["first"] == 501
        and manifest["last"] == 550
        and [e["task"] for e in episodes] == manifest["tasks"],
        "Validation mismatch",
    )
    if not calibrated:
        require(
            [episodes[n - 501]["task"] for n in CLOSED] == [t["task_id"] for t in closed],
            "Changed end-to-end test",
        )
    requests = [prefix(episodes[n - 501]) for n in WRITES]
    images = {}
    for req in requests:
        for name in req["images"]:
            path = folder / "images" / name
            require(path.name == name and sha(path) == manifest["images"][name], "Frame checksum")
            images[name] = base64.b64encode(path.read_bytes()).decode()
    return {"operation": "generate", "requests": requests, "images": images}


def challenge(root, closed, out, replay=None):
    batch = load_cases(root, closed, replay is not None)
    examples = batch["requests"]
    data = root / "data"
    tasks = {t["task_id"]: t for t in queue(data / "queue")}
    progress(phase="code_write", tasks=[r["task"] for r in examples], budget=BUDGET)
    if replay is None:
        emit(batch)
        responses = take()["responses"]
    else:
        responses = [replay(data / "videos", r["task"], 1) for r in examples]
    results = []
    with short.profile():
        for req, pred in zip(examples, responses, strict=True):
            name = req["task"]
            require(name == pred["task"], "Wrong request identifier")
            thought, close, action = pred["text"].partition("</think>")
            answer = {
                "cot": pred["cot"],
                "tokens": pred["output"],
                "stopped": pred["stopped"],
                "thinking": bool(close and thought.strip() and "</think>" not in action),
                "action": action,
            }
            row = {
                "task": name,
                "step": 2,
                "stage": "segment",
                "kind": "write",
                "images": req["images"],
            }
            result = inspect(row, answer, tasks[name], data)
            result["input"] = pred["input"]
            progress(
                phase="code_score", task=name, verdict=result["verdict"], passed=result["stage_pass"]
            )
            results.append(result)
            if replay is None and answer["thinking"]:
                folder = out / "code_writes"
                folder.mkdir(exist_ok=True)
                atomic(folder / f"{name}.json", {"task": name, "action": action})
    atomic(out / "challenge.json", results)
    if replay is not None:
        require(all(r["stage_pass"] for r in results), "Reference scene writes must pass")
