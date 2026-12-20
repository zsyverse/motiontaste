"""Pure file changes shared by the live studio and offline trajectory replay."""

from collections.abc import Callable
from dataclasses import dataclass

from .protocol import batch_items


class EditMismatch(ValueError):
    """The workspace must remain unchanged when any replacement is ambiguous."""

    def __init__(self, index: int, path: str, old: str, hits: int | str):
        super().__init__(
            f"items[{index}].old matches {hits} times in {path}. "
            "Use an exact, unique substring. All items were rolled back."
        )
        self.index = index
        self.hits = hits
        self.path = path
        self.old = old


@dataclass(frozen=True)
class ChangeSet:
    originals: dict[str, str | None]
    pending: dict[str, str]


def prepare_changes(name: str, args: dict, read: Callable[[str], str | None]) -> ChangeSet:
    """Validate the whole batch and stage ordered replacements without writing."""
    if name not in ("write", "edit"):
        raise ValueError(f"Unsupported file operation: {name}")
    originals = {}
    staged = {}
    for index, item in enumerate(batch_items(name, args)):
        path = item["path"]
        if path not in originals:
            originals[path] = read(path)
        if name == "write":
            staged[path] = item["content"]
            continue

        source = staged.get(path, originals[path] or "")
        old = item["old"]
        hits = source.count(old)
        # str.count ignores overlapping occurrences such as "aa" in "aaa".
        if hits == 1 and source.find(old, source.find(old) + 1) >= 0:
            hits = "multiple"
        if hits != 1:
            raise EditMismatch(index, path, old, hits)
        staged[path] = source.replace(old, item["new"], 1)

    changed = {path: text for path, text in staged.items() if text != originals[path]}
    return ChangeSet(originals, changed)
