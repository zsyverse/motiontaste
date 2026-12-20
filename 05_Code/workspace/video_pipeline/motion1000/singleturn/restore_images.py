"""Restore only pinned JPEG observations from local shards and the transferred image cache.

This is a transfer aid, not part of training. The release ZIP already contains images.
No extraction of archive paths, arbitrary files or code. Verify the SHA of SHA256SUMS
from the original host before reading the manifest. Partial transfers can be resumed.
"""

import argparse
import hashlib
import json
import os
import re
import tarfile
import tempfile
from collections import Counter
from pathlib import Path


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def pinned(root, digest):
    manifest = root / "SHA256SUMS"
    raw = manifest.read_bytes()
    require(sha(raw) == digest, "Wrong checksum inventory")
    paths = {}
    for line in raw.decode().splitlines():
        checksum, _, name = line.partition("  ")
        require(re.fullmatch(r"[a-f0-9]{64}", checksum) and name and name not in paths, "Bad entry")
        path = root / name
        require(
            path == path.resolve() and path.is_relative_to(root) and not Path(name).is_absolute(),
            "Unsafe path",
        )
        paths[name] = checksum
        if not name.startswith("agent/images/"):
            require(sha(path.read_bytes()) == checksum, "Changed metadata: " + name)
    require("agent/manifest.json" in paths, "Unpinned image manifest")
    expected = json.loads((root / "agent/manifest.json").read_bytes())["images"]
    require(
        expected and all(re.fullmatch(r"[0-9a-f]{64}\.jpg", k) for k in expected),
        "Unexpected JPEG name",
    )
    require(
        {"agent/images/" + k: v for k, v in expected.items()}
        == {k: v for k, v in paths.items() if k.startswith("agent/images/")},
        "Image manifest mismatch",
    )
    return expected


def rebuild(root, digest, archives, unpacked, cache):
    root = root.resolve()
    want = pinned(root, digest)
    dest = root / "agent/images"
    dest.mkdir(exist_ok=True)
    pending = set(want)
    totals = Counter()
    for name in dest.iterdir():
        require(
            name.name in pending
            and name.resolve() == name
            and sha(name.read_bytes()) == want[name.name],
            "Unrecognised or damaged local image: " + name.name,
        )
        pending.remove(name.name)
        totals["present"] += 1

    def take(name, blob, origin):
        if sha(blob) != want[name]:
            return
        with tempfile.NamedTemporaryFile(dir=root) as tmp:
            tmp.write(blob)
            tmp.flush()
            os.link(tmp.name, dest / name)
        pending.remove(name)
        totals[origin] += 1

    for where in archives:
        for path in sorted(where.glob("full-*.tar.gz")):
            with tarfile.open(path, "r|gz") as archive:
                for m in archive:
                    parts = m.name.split("/")
                    if (
                        m.isfile()
                        and len(parts) == 3
                        and parts[1] == "images"
                        and parts[2] in pending
                        and 0 < m.size <= 8 * 1024 * 1024
                    ):
                        take(parts[2], archive.extractfile(m).read(), "shards")
    for p in unpacked:
        for path in p.glob("*.jpg"):
            if path.name in pending and not path.is_symlink() and path.is_file():
                take(path.name, path.read_bytes(), "unpacked")
    for p in cache:
        for path in sorted(p.glob("*/*/images/*.jpg")):
            if path.name in pending and not path.is_symlink() and path.is_file():
                take(path.name, path.read_bytes(), "snapshots")
    print("Restored", dict(totals), "needed", len(want), "missing", len(pending), flush=True)
    require(not pending, "Incomplete. First missing observation: " + (sorted(pending) or [""])[0])
    require(all(sha((dest / k).read_bytes()) == v for k, v in want.items()), "Image changed after copy")
    print("Verified full observation set", len(want), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("digest")
    for arg in ("shards", "images", "cache"):
        p.add_argument("--" + arg, type=Path, default=[], action="append")
    a = p.parse_args()
    rebuild(a.root, a.digest, a.shards, a.images, a.cache)
