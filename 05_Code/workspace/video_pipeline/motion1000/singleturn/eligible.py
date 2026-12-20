"""Verify the trace, source and target boundaries before joining independent cohorts."""

import hashlib
import json
import re
import tarfile
from pathlib import Path

from posttraining.files import require

from ..choose import canon
from ..view1k.pack import read, rows, sha, supervises_scene
from .prompts import HEADER, STOP
from .single_response import content_hash


def original(source, images):
    """Return the original, immutable episodes with the prepared tensor receipts."""
    expected = read(source / "verification/cohorts.json")
    order = [tid for key in ("train", "heldout", "unused") for tid in expected[key]["tasks"]]
    groups = [x for key in ("train", "heldout", "unused") for x in expected[key]["parts"]]
    n = 0
    for shard, hash_ep, hash_audit in groups:
        path = source / "qwen" / (shard + ".tar.gz")
        require(
            sha(path) == Path(str(path) + ".sha256").read_text().split()[0], "Damaged source archive"
        )
        with tarfile.open(path) as archive:

            def get(name, shard=shard):
                member = archive.getmember(shard + "/" + name)
                require(member.isfile(), "Missing archive record")
                return archive.extractfile(member).read()

            meta = json.loads(get("manifest.json"))
            require(
                meta["episodes_sha256"] == hash_ep and meta["audit_sha256"] == hash_audit,
                "Different source",
            )
            for name, h in meta["images"].items():
                require(re.fullmatch("[a-f0-9]{64}[.]jpg", name), "Unexpected frame name")
                data = get("images/" + name)
                require(hashlib.sha256(data).hexdigest() == h, "Wrong original image")
                stash(images, name, data, h)
            receipts = json.loads(get("verified.json"))["checks"]
            ep = get("episodes.jsonl")
            audit = get("audit.jsonl")
            require(
                hashlib.sha256(ep).hexdigest() == hash_ep
                and hashlib.sha256(audit).hexdigest() == hash_audit,
                "Original episode digest mismatch",
            )
            for row, r, proof in zip(
                map(json.loads, ep.splitlines()),
                receipts,
                map(json.loads, audit.splitlines()),
                strict=True,
            ):
                require(order[n] == row["task"] == r["task"] == proof["task"], "Changed source order")
                n += 1
                yield n, row, r, proof
    require(n == len(order) == 1500, "Incomplete original cohort")


def stash(folder, name, data, h):
    if folder is None:
        return
    path = folder / name
    if path.exists():
        require(sha(path) == h, "Different image under the same name")
    else:
        path.write_bytes(data)


def groups(root, images=None):
    """Read original producer file names, never a glob over unfinished training examples."""
    origin = root.resolve() / "snapshots"
    seen = set()
    for batch in sorted(p for p in origin.iterdir() if p.is_dir() and not p.name.startswith(".")):
        source = (
            root.parent / "sft_remaining/queue.jsonl"
            if batch.name == "js2"
            else root / "queues" / (batch.name + ".jsonl")
        )
        tag = sha(source)
        tasks = {r["task_id"]: r for r in rows(source)}
        prefix = []
        for part in sorted(batch.iterdir()):
            if not re.fullmatch(r"[0-9]{4}-[0-9]{4}", part.name):
                continue
            info = read(part / "receipt.json")
            data = part / "records.jsonl"
            require(
                info["queue"] == tag
                and sha(data) == info["sha256"]
                and info["name"] == batch.name
                and info["prefix"] == prefix,
                "Wrong prefix or queue digest",
            )
            require(
                part.name == f"{len(prefix) + 1:04d}-{len(prefix) + len(info['tasks']):04d}",
                "Incorrect range",
            )
            prefix.extend(info["tasks"])
            n = frames = 0
            expected = set()
            hashes = info["images"]
            for name, h in hashes.items():
                path = part / "images" / name
                require(
                    re.fullmatch(r"[0-9a-f]{64}\.jpg", name)
                    and path.resolve() == path.absolute()
                    and sha(path) == h,
                    "Corrupt observation",
                )
            for tid, record in zip(info["tasks"], rows(data), strict=True):
                task = tasks[tid]
                ep = record["episode"]
                audit = record["audit"]
                require(
                    tid == ep["task"] == audit["task"]
                    and ep["source_ids"] == task["meta"]["source_ids"]
                    and ep["prompt_sha256"] == content_hash(task["prompt"].strip().casefold())
                    and audit["frames"] == task["canvas"]["durationInFrames"]
                    and audit["decoded_again"]
                    and ep["mp4_sha256"] == audit["mp4_sha256"]
                    and tid not in seen,
                    "Unverified, changed or duplicated subject",
                )
                require(
                    len(ep["turns"]) == audit["steps"]
                    and ep["turns"][-1]["verdict"] == "finish"
                    and any(map(supervises_scene, ep["turns"]))
                    and ep["text"].count(HEADER) == len(ep["turns"])
                    and ep["text"].count("<|image_pad|>") == len(ep["images"]),
                    "Broken conversation",
                )
                seen.add(tid)
                frames += audit["frames"]
                n += len(record["single"])
                for name in ep["images"]:
                    require(name in hashes, "Missing referenced observation")
                    expected.add(name)
                if images is not None:
                    # The caller can copy only accepted rows by requesting them individually.
                    for name in set(ep["images"]):
                        stash(images, name, (part / "images" / name).read_bytes(), hashes[name])
                for a in record["single"]:
                    idx = a["source_step"] - 1
                    reply = ep["text"].split(HEADER)[idx + 1].partition(STOP)[0] + STOP
                    require(
                        a["source"] == tid
                        and a["source_ids"] == ep["source_ids"]
                        and not ep["turns"][idx]["ignore"]
                        and content_hash(reply) == a["answer_sha256"]
                        and a["text"].partition(HEADER)[2] == reply,
                        "Changed teacher target",
                    )
                yield batch.name, task, record, part
            require(
                set(hashes) == expected and info["frames"] == frames and info["single"] == n,
                "Missing rows or extra image",
            )


class Split:
    def __init__(self, forbidden):
        self.ids = set()
        self.text = set()
        self.refs = set()
        self.videos = set()
        self.forbidden = forbidden

    def reserve(self, task, ep):
        tid = task["task_id"]
        sources = set(task["meta"]["source_ids"])
        text = canon(task["prompt"])
        movie = ep["mp4_sha256"]
        require(tid == ep["task"] and text and sources, "Missing training identity")
        if tid in self.forbidden or tid in self.ids:
            return "subject"
        if text in self.text:
            return "same_prompt"
        if self.refs & sources:
            return "same_source"
        if movie in self.videos:
            return "same_movie"
        self.ids.add(tid)
        self.refs.update(sources)
        self.text.add(text)
        self.videos.add(movie)
        return None
