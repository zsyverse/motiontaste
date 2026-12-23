"""Package only the manuscript and anonymous, self-contained typesetting inputs."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "BUILD.md",
    "acl.sty",
    "acl_natbib.bst",
    "build.sh",
    "common.tex",
    "custom.bib",
    "gen/typeset.py",
    "generated/evidence.json",
    "generated/metrics.tex",
    "main_en.tex",
    "main_zh.tex",
    "figs/s3-f45.jpeg",
    "figs/s7-f45.jpeg",
    "figs/after.jpeg",
    "figs/before.jpeg",
    "figs/later.jpeg",
    "figs/draft-first.jpeg",
    "figs/draft-final.jpeg",
    "figs/draft-image.tex",
    "figs/drafts.tex",
    "figs/audit.tex",
    "figs/stages.tex",
    "figs/overview.tex",
    "figs/ends.tex",
    "figs/late.tex",
    "figs/quality.tex",
    "figs/replyroles.tex",
    "figs/gallery.tex",
    "figs/process.tex",
    "figs/main.tex",
    "figs/ablation.tex",
    "figs/filter.tex",
    "figs/flow.tex",
    "figs/gates.tex",
    "figs/repair.tex",
    "figs/roles.tex",
)


def write(archive, name, content):
    item = ZipInfo(name)
    item.external_attr = (0o100755 if name == "build.sh" else 0o100644) << 16
    archive.writestr(item, content, compress_type=ZIP_DEFLATED, compresslevel=9)


def main():
    out = ROOT / "out" / "MotionTaste_source.zip"
    out.parent.mkdir(exist_ok=True)
    temp = out.with_suffix(".tmp")
    lines = []
    with ZipFile(temp, "w") as archive:
        for name in sorted(FILES):
            path = ROOT / name
            if path.resolve() != path or not path.is_file():
                raise ValueError(f"Missing or redirected input: {name}")
            body = path.read_bytes()
            lines.append(f"{hashlib.sha256(body).hexdigest()}  {name}\n")
            write(archive, name, body)
        write(archive, "MANIFEST.sha256", "".join(lines).encode())
    with ZipFile(temp) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Corrupt zip entry: {bad}")
    temp.replace(out)
    print(f"{out.name} contains {len(lines)} inputs and a SHA-256 manifest")


if __name__ == "__main__":
    main()
