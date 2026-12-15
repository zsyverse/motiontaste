#!/bin/bash
# 换掉正在跑的渲染服务（改了 codex_render_server.py 之后用）：./restart_render_server.sh <当前批次名>
# 新服务启动时会让同端口的旧服务退出；下一批开始时，那一批自己的服务再接管。正在渲染的请求会失败一次，Codex 会重试。
cd ~/motiontaste/server_bundle_all_20261211/work/pipeline || exit 1
RENDER_PORT=8766 RENDER_CONCURRENCY=8 RENDER_PARALLEL=12 PYTHONDONTWRITEBYTECODE=1 nohup setsid $HOME/miniconda3/bin/python3 codex_render_server.py \
  "$HOME/motiontaste/server_bundle_all_20261211/video_pipeline/$1" >> "../../video_pipeline/$1.render.log" 2>&1 < /dev/null &
echo restarted
