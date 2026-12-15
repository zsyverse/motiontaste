#!/bin/sh
# 一次性安装：渲染用的 node 依赖（版本已锁定）、Remotion 用的无头浏览器、Python 依赖。
set -e
cd "$(dirname "$0")/video_pipeline"
npm install
# 服务器连不上 remotion.media 时这一步会失败：把别处下载好的 chrome-headless-shell 放到
# video_pipeline/node_modules/.remotion/chrome-headless-shell/{linux64,VERSION} 后重跑本脚本即可
node -e "import('@remotion/renderer').then(r => r.ensureBrowser()).then(() => console.log('browser ready'))"
"${PYTHON:-python3}" -m pip install pillow requests
echo "setup done"
