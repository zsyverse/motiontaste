# 完整视频轨迹

每行是一条从需求开始、以成功 `finish` 结束的完整对话。每个视频都有独立目录。主清单 `trajectories.jsonl` 和 `videos/` 一起构成可离线使用的交付包。解压后的所有路径均相对于本文件。实际数量、帧数和文件摘要见 `verified.json`。

## 先看一条

```python
import json
from pathlib import Path

with Path("trajectories.jsonl").open(encoding="utf-8") as stream:
    video = json.loads(next(stream))
print(video["task_id"], video["task"]["prompt"])
print(video["video"])
for step in video["steps"]:
    print(step["step"], step["kind"], step["verdict"], step["ignore"])
```

- `task` 保存来源、需求、画幅、帧率和时长。`ordinal` 是通过资格检查的时间顺序，从 1 开始。
- `tools` 和 `messages` 保存完整对话。每次助手动作带原始 `reasoning_content` 和 `tool_calls`。观察图片用 `file` 指向包内 JPEG，源码、检查意见和错误信息按原顺序保留。老师没有返回思考时保留空值。
- `steps` 与助手动作一一对应。`ignore` 为空表示这一轮的思考和调用可以参与监督。有原因的轮次留在上下文中，损失权重为零。训练另有每个视频一条序列的 Qwen 版本。
- `video` 指向 H.264 MP4。`video_sha256` 可核对成片。`directory` 中有 `video_plan.json`、`src/`、`out/quality_gate.json` 以及完整的 `trace/` 记录。

## 复现老师当时看到的内容

`trace/agent.json` 展示全程对话，其中的图片相对于 `trace/`。教师调用可能只带最近若干轮及较早工作的摘要。要复核某一步实际发送的输入，读 `trace/decisions/0001.json` 等逐次快照。工具回执、每步执行结果、图片和采样设置分别在 `trace/calls.jsonl`、`trace/turns.json`、`trace/snaps/` 和 `trace/teacher.json`。原始历史包含纠错前的失败状态，不能把每个动作都当成正确示范。

## 检查交付

Linux 下在解压目录执行。校验程序只读取文件，不执行生成的 TSX，也不会调用 API。

```sh
sha256sum -c SHA256SUMS --quiet
python3 -B verify_trajectories.py --count "$(python3 -c 'import json; print(json.load(open("verified.json"))["videos"])')"
```

如需渲染代码，使用项目提供的隔离环境。技术验收检查了视频流、运动、尺寸、轨迹因果顺序和文件一致性。画面是否准确传达需求、文字是否清楚、设计是否令人满意仍需要人工复核。
