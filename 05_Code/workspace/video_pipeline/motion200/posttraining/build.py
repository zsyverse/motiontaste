"""Build the stage index and the offline review page."""

if __package__:
    from . import _compat as _compat
else:
    import _compat as _compat

from posttraining.curriculum import main as index
from posttraining.review import build

if __name__ == "__main__":
    index()
    build()
