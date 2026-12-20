"""Read verified candidate rows in memory through the original public API."""

if __package__:
    from . import _compat as _compat
else:
    import _compat as _compat

from posttraining.curriculum import main as verify
from posttraining.selection import selected_rows as selected_rows

if __name__ == "__main__":
    verify()
