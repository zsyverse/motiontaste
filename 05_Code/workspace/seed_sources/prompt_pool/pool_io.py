"""Publish complete pipeline files with a same-filesystem rename."""
import os
import tempfile
from pathlib import Path


def write_text_atomic(path, text):
    path = Path(path)
    directory = os.environ.get("PROMPT_POOL_STAGING_DIR") or path.parent
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as output:
        temp = Path(output.name)
        try:
            with output:
                output.write(text.encode("utf-8"))
                os.fchmod(output.fileno(), mode)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
