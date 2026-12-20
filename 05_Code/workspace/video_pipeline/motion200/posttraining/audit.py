"""Historical entry point. Prefer python3 -B video_pipeline audit at the root."""

if __package__:
    from . import _compat as _compat
else:
    import _compat as _compat

from posttraining.audit import audit as main

if __name__ == "__main__":
    main()
