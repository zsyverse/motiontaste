#!/bin/bash
# One diagnostic batch in the same isolated CPU runtime.
set -e
source pipeline-src/motion1000/view1k/env.sh
export RENDER_CONCURRENCY=1
python3 -Bu -m motion1000.view1k.write_probe "$@"
