# MotionTaste SFT data (2026-12-12)

Teacher trajectories for fine-tuning a small open model to write Remotion (TSX) motion-graphics videos.
One line per video in each `*.by_video.jsonl`; each line holds the task id and its samples.

| File | Videos |
|---|---|
| `server_batch_codex_astra_sft2k_20261211.by_video.jsonl` | 289 |
| `server_batch_codex_astra_sft1k_20261212.by_video.jsonl` | 799 |
| `server_batch_codex_astra_sft8k_rest_20261212.by_video.jsonl` | 236 |
| `local_batch_codex_astra_sft2k_20261211.by_video.jsonl` | 50 |
| `local_batch_codex_astra_20261211.by_video.jsonl` | 3 |

Total: 1377 videos, 8188 samples (plan 1377, shared 1377, segment 2484, revise 2127, agent 823).
All videos passed the acceptance audit. All tasks come from the training splits; none are from the benchmark or validation sets.

- Format: see `DATA_FORMAT.md` (chat messages in Qwen3.5 format; images are data URIs).
- Build training files: `python3 prepare_sft.py <out_dir> *.by_video.jsonl [--val-ratio 0.05] [--types plan,shared,segment,revise]`
