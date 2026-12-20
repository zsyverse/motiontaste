#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
student="$PWD/../full500_stream/student12"
( cd "$student"; sha256sum -c --quiet files.sha256 )
( cd ../full500_stream; sha256sum --quiet -c ../singleturn_20261220/pack/runtime.sha256 )
export PYTHONPATH="$PWD:$student:$PWD/../full500_stream:$PWD/../deps"
exec 9>.gpu4.lock
flock -n 9 || exit 1
exec python -Bu predict_one.py "$@"
