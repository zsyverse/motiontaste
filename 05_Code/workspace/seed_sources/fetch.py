"""Download the text files of every source repo listed in sources.json into work/refs/<id>/.

    python3 seed_sources/fetch.py [id ...]        # no ids = all sources with "fetch": true

Each repo is cloned shallow and blobless, only text files matching KEEP are checked out, files over MAX_BYTES are
dropped, and .git is removed. The commit that was fetched is written to work/refs/<id>/.source.json so a unit can
always be traced back to `https://github.com/<repo>/blob/<commit>/<path>`. Existing directories are skipped.
"""
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFS = ROOT / "work" / "refs"
KEEP = ["*.tsx", "*.ts", "*.jsx", "*.js", "*.mjs", "*.css", "*.scss", "*.html", "*.vue", "*.svelte", "*.md", "*.mdx",
        "*.py", "package.json", "registry*.json", "LICENSE*", "LICENCE*", "COPYING*"]
MAX_BYTES = 400_000


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=900)


def fetch(src):
    dest = REFS / src["id"]
    if dest.exists():
        return src["id"], "exists"
    tmp = REFS / (src["id"] + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    r = git("clone", "--depth", "1", "--filter=blob:none", "--no-checkout", f"https://github.com/{src['repo']}.git", str(tmp))
    if r.returncode:
        return src["id"], "clone failed: " + r.stderr.strip()[-200:]
    git("sparse-checkout", "set", "--no-cone", *KEEP, *src.get("keep", []), cwd=tmp)
    r = git("checkout", cwd=tmp)
    if r.returncode:
        shutil.rmtree(tmp, ignore_errors=True)
        return src["id"], "checkout failed: " + r.stderr.strip()[-200:]
    commit = git("rev-parse", "HEAD", cwd=tmp).stdout.strip()
    date = git("log", "-1", "--format=%cs", cwd=tmp).stdout.strip()
    shutil.rmtree(tmp / ".git")
    dropped = 0
    for f in tmp.rglob("*"):
        if f.is_symlink() or (f.is_file() and f.stat().st_size > MAX_BYTES):
            f.unlink()
            dropped += 1
    (tmp / ".source.json").write_text(json.dumps({"repo": src["repo"], "commit": commit, "commit_date": date, "dropped_large_files": dropped}))
    tmp.rename(dest)
    return src["id"], f"ok {commit[:8]} {date}"


def main():
    sources = [s for s in json.loads((Path(__file__).parent / "sources.json").read_text()) if s.get("fetch")]
    if sys.argv[1:]:
        sources = [s for s in sources if s["id"] in sys.argv[1:]]
    REFS.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        for sid, msg in ex.map(fetch, sources):
            print(f"{sid:28s} {msg}", flush=True)


if __name__ == "__main__":
    main()
