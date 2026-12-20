"""Build strict one-question, one-answer examples from the original acceptance-time split."""

import argparse
import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path

from harness import context
from posttraining.files import require

from ..view1k.challenge import CLOSED, WRITES
from ..view1k.pack import read, rows, sha
from ..view1k.score_actions import parse
from .prompts import CODE, HEADER, PLAN, STOP, TARGETS, prompt, question, template


def hashed(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def dump(path, data):
    """The same input should always reproduce the same dataset."""
    if path.exists():
        require(path.read_text() == data, f"Refusing to overwrite changed {path.name}")
    else:
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(data)
        temp.replace(path)


def parent_rows(root, expanded=False):
    """Read the pilot or the full release. Compare each answer with its actual old Qwen training span."""
    inventory = read(root / "verification/cohorts.json")
    expected = inventory["train"]["tasks"] + inventory["heldout"]["tasks"]
    if expanded:
        expected += inventory["unused"]["tasks"]
    size = 1500 if expanded else 550
    require(len(expected) == len(set(expected)) == size, "Unexpected training split")
    master = root / "trajectories.jsonl"
    require(sha(master) == read(root / "verification/master.json")["sha256"], "Master mismatch")
    offset = 0
    original = rows(master)
    for path in sorted((root / "qwen").glob("full-*.tar.gz")):
        if offset == size:
            break
        name = path.name.removesuffix(".tar.gz")
        require(sha(path) == Path(str(path) + ".sha256").read_text().split()[0], "Archive digest")
        with tarfile.open(path) as arc:
            file = arc.extractfile(name + "/episodes.jsonl")
            for line in file:
                prev, raw = json.loads(line), next(original)
                require(
                    raw["ordinal"] == offset + 1
                    and raw["task_id"] == expected[offset] == prev["task"]
                    and raw["steps"] == prev["turns"]
                    and prev["source_ids"] == raw["task"]["meta"]["source_ids"],
                    "Mismatched trajectory",
                )
                yield raw, prev["text"]
                offset += 1
    require(offset == size, "Incomplete original data")


def selection(raw):
    """Keep only the first isolated plan and a clean first write in an empty scene workspace."""
    p, c = raw["steps"][:2]
    msgs = raw["messages"]
    if not (
        p["step"] == 1
        and p["kind"] == "write"
        and p.get("files") == [PLAN]
        and p["verdict"] == "partial"
        and p["ignore"] in (None, "long")
    ):
        return
    require(
        [m["role"] for m in msgs[:5]] == ["system", "user", "assistant", "tool", "assistant"],
        "Bad history",
    )
    if not p["ignore"]:
        yield "plan", 0, None
    if c["ignore"] or c["kind"] != "write" or c["verdict"] != "accept" or c.get("files") != list(CODE):
        return
    require(
        c["step"] == 2
        and msgs[3]["content"].startswith("Saved video_plan.json.\nOK: ")
        and "Missing files: src/Shared.tsx, src/Segment_1.tsx." in msgs[3]["content"],
        "Reference must contain only the compiled plan",
    )
    item = msgs[2]["tool_calls"][0]["arguments"]["items"][0]
    require(item["path"] == PLAN, "Missing plan")
    yield "scene", 1, item["content"]


def example(task, ordinal, mode, reply, *, plan=None, original=None, spec=None):
    prefix = prompt(task, mode, plan)
    full = template(question(task, mode, plan), reply)
    require(
        full.startswith(prefix)
        and full.count(HEADER) == 1
        and full.endswith(STOP)
        and full.count(STOP) == 3
        and full.count("<|im_start|>") == 3,
        "Expected one supervised answer",
    )
    target = full[len(prefix) :]
    if original is not None:
        require(target == original, "Assistant text differs from the accepted source")
    thought, sep, body = target.removesuffix(STOP).partition("\n</think>\n\n")
    require(
        sep and thought and thought == reply["reasoning_content"].strip(),
        "Missing or changed reasoning",
    )
    parsed, fixes = parse(body)
    calls = [{k: c[k] for k in ("name", "arguments")} for c in reply["tool_calls"]]
    require(
        not fixes and parsed == calls and len(calls) == 1 and calls[0]["name"] == "write",
        "Expect exactly one native write call without repairs",
    )
    paths = [x["path"] for x in calls[0]["arguments"]["items"]]
    require(paths == list(TARGETS[mode]), "Bad write targets")
    tok = context.resources()[0]

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    ids = encode(target)
    cot = ids.index(tok.token_to_id("</think>"))
    require(0 < len(encode(thought)) <= 10000 and cot > 0, "Invalid thinking span")
    if spec is not None:
        require(
            not spec["ignore"]
            and spec["has_reasoning"]
            and spec["targets"] == len(ids)
            and spec["cot"] == cot
            and spec["files"] == paths,
            "Wrong inherited labels",
        )
    seq = encode(full)
    require(
        len(seq) <= 49152 and seq[-len(ids) :] == ids and seq[: -len(ids)] == encode(prefix),
        "Truncation or changed target boundary",
    )
    turn = {
        "step": 1,
        "kind": "write",
        "verdict": "partial" if mode == "plan" else "accept",
        "stage": mode,
        "ignore": None,
        "has_reasoning": True,
        "files": paths,
        "targets": len(ids),
        "cot": cot,
    }
    return {
        "task": task["task_id"] + "@" + mode,
        "source": task["task_id"],
        "ordinal": ordinal,
        "mode": mode,
        "source_step": spec["step"] if spec else 1,
        "source_ids": task["meta"]["source_ids"],
        "text": full,
        "images": [],
        "turns": [turn],
        "tokens": len(seq),
        "prefix_sha256": hashed(prefix),
        "answer_sha256": hashed(target),
        "plan_sha256": hashed(plan) if plan is not None else None,
    }


def info(examples):
    return {
        "rows": len(examples),
        "videos": len({r["source"] for r in examples}),
        "modes": dict(Counter(r["mode"] for r in examples)),
        "peak": max(r["tokens"] for r in examples),
        "inputs": sum(r["tokens"] for r in examples),
        **{k: sum(r["turns"][0][k] for r in examples) for k in ("targets", "cot")},
        "over_12288": sum(r["turns"][0]["targets"] - 1 > 12288 for r in examples),
    }


def export(folder, name, examples):
    require(len({r["task"] for r in examples}) == len(examples), "Duplicate training example")
    filename = folder / (name + ".jsonl")
    dump(
        filename,
        "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in examples),
    )
    return {**info(examples), "sha256": sha(filename)}


def build(root, out, expanded=False):
    out.mkdir(parents=True, exist_ok=True)
    split = {"train": [], "validation": []}
    trials = []
    for raw, source in parent_rows(root, expanded):
        number = raw["ordinal"]
        partition = "validation" if 501 <= number <= 550 else "train"
        answers = source.split(HEADER)[1:]
        for phase, i, plan in selection(raw):
            target = answers[i].split(STOP)[0] + STOP
            reply = raw["messages"][2 + 2 * i]
            row = example(
                raw["task"], number, phase, reply, plan=plan, original=target, spec=raw["steps"][i]
            )
            split[partition].append(row)
            if number in WRITES and phase == "scene":
                trials.append(
                    {
                        "ordinal": number,
                        "task": raw["task"],
                        "plan": plan,
                        "input": row["prefix_sha256"],
                    }
                )
        if number in CLOSED:
            trials.append({"ordinal": number, "task": raw["task"]})
    for key in ("source", "ordinal", "prefix_sha256", "answer_sha256"):
        require(
            {r[key] for r in split["train"]}.isdisjoint(r[key] for r in split["validation"]),
            "Overlap: " + key,
        )
    refs = [{s for r in group for s in r["source_ids"]} for group in split.values()]
    require(not refs[0] & refs[1], "Overlapping sources")
    require([t["ordinal"] for t in trials] == [*CLOSED, *WRITES], "Missing fixed evaluation inputs")
    dump(out / "trials.json", json.dumps(trials, indent=1, ensure_ascii=False) + "\n")
    summary = {name: export(out, name, examples) for name, examples in split.items()}
    summary.update(
        trials_sha256=sha(out / "trials.json"), parent_sha256=sha(root / "trajectories.jsonl")
    )
    summary["train_scene"] = info([r for r in split["train"] if r["mode"] == "scene"])
    dump(out / "manifest.json", json.dumps(summary, indent=1) + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--expanded", action="store_true")
    args = p.parse_args()
    print(json.dumps(build(args.source, args.directory, args.expanded), indent=1))
