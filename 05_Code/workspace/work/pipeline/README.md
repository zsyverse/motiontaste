# Prompt-pool pipeline tools

Rebuilt 2026-12-05 from the session transcript after a reboot emptied the session scratchpad where these scripts used to
live. They now live here so that a reboot cannot remove them. Job briefs, logs and done-markers are in `agyq/`.

- `cx_run.sh <job> <output file>`: one Codex job (gpt-6.2-sol, high, plugins off).
- `pipe_part.sh <iteration> <short> <part>`: write, review, revise, re-review, second revise, re-review for one part.
- `make_cx_write_type.py`, `make_cx_write_video.py <iteration> <short> <part size>`: writer briefs.
- `make_pipe_briefs.py <iteration> <short> <style|coverage|type|video|styletype>`: reviewer and reviser briefs; prints the queue lines.
- `merge_all.sh`: rebuild iterations (`rebuild_iter.py`), check, `style_merge.sh` (style iterations, `style_post.py`, `merge_pool.py`, pool check).
- Not rebuilt yet: `make_cx_write.py` (style writer), `make_cx_write_styletype.py`, `make_cx_write_cov.py`, the supervisor scripts.
