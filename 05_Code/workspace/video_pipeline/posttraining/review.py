"""Render the local review application from verified metadata and relative links."""

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .curriculum import inventory
from .files import REPORTS, SHORT, local, read, require, save, workspace
from .selection import verify_manifest


def evidence_links(cards):
    links = set()
    for doc in cards:
        root = workspace(SHORT / "videos", doc["task"])
        names = ["trace/calls.jsonl", "run_summary.json"]
        if doc["steps"]:
            names.append("trace/turns.json")
        if doc["media"]:
            names.append(doc["media"])
        for step in doc["steps"]:
            names.append(f"trace/decisions/{step['step']:04d}.json")
            names.extend("trace/" + ref for ref in step["previews"])
        for name in names:
            path = local(root, name)
            require(path.is_file(), f"Broken evidence link: {path}")
            links.add(path)
    return links


def build():
    catalog = verify_manifest()
    cards = read(REPORTS / "inspection.json")
    summary = read(REPORTS / "summary.json")
    course = read(REPORTS / "curriculum.json")
    require(course == inventory(), "Stage index out of date. Run stages first.")
    links = evidence_links(cards)
    env = Environment(loader=FileSystemLoader(REPORTS), autoescape=True, undefined=StrictUndefined)
    env.policies["json.dumps_kwargs"] = {"ensure_ascii": False, "separators": (",", ":")}
    env.filters["countfmt"] = lambda n: f"{n:,}"
    page = env.get_template("layout.html").render(
        cards=cards,
        s=summary,
        p=summary["policy"],
        checks=summary["checks"],
        selected=summary["train_candidates"],
        catalog=catalog,
        curriculum=course,
        follow=course["after_failure_or_rejection"],
        styles=(REPORTS / "review.css").read_text(),
        script=(REPORTS / "review.js").read_text(),
        data={"cards": cards, "summary": summary, "views": course["views"]},
    )
    require("reasoning_content" not in page and "DEEPSEEK_API_KEY" not in page, "Unexpected payload")
    save(REPORTS / "index.html", page)
    print("Verified", len(links), "unique evidence links")


if __name__ == "__main__":
    build()
