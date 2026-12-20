"""Historical full-decode command. Never renders a video."""

if __package__:
    from . import _compat as _compat
else:
    import _compat as _compat

from posttraining.media import main

if __name__ == "__main__":
    main()
