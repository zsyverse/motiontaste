# 造 SFT 数据（详细说明）

下面的路径都相对于包的根目录；`setup.sh`、`run_batch.sh` 在根目录。

方式：Codex（默认 gpt-6.3-astra，high）在 Remotion 工作区里自由构思、自己渲染自查，按数据格式交付
`video_plan.json` + `src/Shared.tsx` + `src/Segment_N.tsx`；一次运行导出五类样本：规划、Shared、逐段、修改、智能体轨迹。

## 目录（解压后保持这个结构，脚本按相对位置找彼此）

| 路径 | 内容 |
|---|---|
| `setup.sh` | 一次性安装依赖 |
| `run_batch.sh` | 跑一批并导出 |
| `work/pipeline/make_contract_batch.py` | 建工作区、并行跑 Codex、记录文件和图片快照、转换轨迹 |
| `work/pipeline/contract_tools.py` | `compile` / `validate` / `audit` / `export` |
| `work/pipeline/trajectory_tools.py` | 把 Codex 会话还原成智能体轨迹和修改样本，去掉本机路径和用户名 |
| `work/pipeline/codex_render_server.py` | 渲染服务（Codex 沙箱里起不了浏览器，渲染和验收都走它，一次一条） |
| `work/pipeline/sample_tasks.py` | 从训练子集抽题目（不会抽到留出测试集 / 验证集） |
| `work/pipeline/tasks_codex_astra_sft2k_20261211.jsonl` | 第一批的 339 个题目（抽新题时用 `--exclude` 排除它） |
| `work/pipeline/tasks_codex_astra_sft2k_20261211.remaining.jsonl` | 其中本机没跑完的 289 个：**服务器上先跑这个** |
| `work/pipeline/tasks_codex_astra_sft2k_20261211.done_local.jsonl` | 本机已跑完的 50 个（都入选，样本在本机，不用重跑） |
| `video_pipeline/pipeline/` | 规划提示词、编译、验收、拼样本提示词（`contract.py` 与 9B 推理流水线 `run_v2.py` 共用） |
| `video_pipeline/renderer/` | Remotion 渲染脚本和模板 |
| `video_pipeline/package.json` | node 依赖，版本锁定为本机所用版本 |
| `dataset/` | 完整的任务划分（见 `dataset/README.md`）；抽题默认用 `train/premium/premium_10000.jsonl` |

## 服务器上要先有的

- Node.js（本机 v26.8.1）、npm；Python ≥ 3.10；`curl`。
- Codex CLI（本机 0.177.1），并已登录（`codex login`）。会话记录要在 `~/.codex/sessions/` 下，轨迹转换从那里读。
- Linux 上无头浏览器需要系统库（libnss3、libatk、libgbm 等，见 Remotion 文档 “Linux dependencies”）；`setup.sh` 只下载浏览器本身。

## 步骤

```sh
./setup.sh                                   # 装依赖，只需一次
# 第一批剩下的 289 条（6 路并行）
./run_batch.sh batch_codex_astra_sft2k_20261211 work/pipeline/tasks_codex_astra_sft2k_20261211.remaining.jsonl 6
# 之后要更多数据时再抽新题
cd work/pipeline
python3 sample_tasks.py 1000 tasks_astra_b2.jsonl --seed 2 --exclude tasks_codex_astra_sft2k_20261211.jsonl   # 默认从精选任务 premium_10000 里抽
cd ../..
./run_batch.sh batch_codex_astra_b2 work/pipeline/tasks_astra_b2.jsonl 6     # 6 路并行
```

- 断点续跑：重新运行同一条 `run_batch.sh`，已完成的任务（有 `trace/info.json`）自动跳过。
- 换模型：`CODEX_MODEL=gpt-6.2-sol ./run_batch.sh …`。同时跑多批：每批设不同的 `RENDER_PORT`。
- 并行数：渲染是串行的，并行太多会排队；本机（16 GB）6 路时每条约 5–12 分钟。先用小批量看日志再加。

## 产物

`video_pipeline/<批次>/` 下每个任务一个工作区；批次目录里：
- `samples.jsonl`：一行一个样本（`type`: plan / shared / segment / revise / agent），训练时直接混训。
- `samples_by_video.jsonl`：一行一条视频（题目、画幅、验收结果、教师模型 + 这条视频的全部样本），按视频划分训练 / 验证集用这个。
- `../<批次>.log`：每完成一条一行（耗时、验收结果、轨迹转换情况）。

只导出验收为 accept 的视频（`export … --include-review` 可带上 review）。智能体轨迹在转换不完整时自动排除（看过的图找不回、回放对不上等），原因记在各工作区 `trace/info.json` 的 `exclusions`。

## 本机实测（gpt-6.3-astra）

50 条：50/50 入选，平均 4.5 万 tokens / 条，共 303 个样本（每条约 6 个）。

## 没在 Linux 上验证过的地方

整套脚本只在 macOS 上跑过。路径、脚本解释器（sh）、去隐私规则（/home、/root）已按 Linux 改过，但 Codex 在 Linux 沙箱里的行为、
无头浏览器的系统库没有实测。先用 3–5 条小批量确认：有 `out/final.mp4`、日志里是 `verdict: ACCEPT`、`replay OK`。
