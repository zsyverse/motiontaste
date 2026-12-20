#!/bin/bash
set -eu
cd "$(dirname "$0")"
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
export EVAL_URL=http://127.0.0.1:39490/v1
curl --noproxy '*' -sfm 6 127.0.0.1:39490/v1/models |grep -q qwen-agent-v2
python3 resume_agent.py
python3 -u paired_agent.py
python3 -u summary_agent.py
