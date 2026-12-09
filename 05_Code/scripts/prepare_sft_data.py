#!/usr/bin/env python3
"""Convert MotionTaste harness trajectories to ms-swift multimodal JSONL format.

Input JSONL schema (one trajectory per line):
{
  "id": "traj_0001",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "...", "mask_loss": true},  # e.g. c_bad turn
    {"role": "tool", "content": "<image>\\ncheck failed: ..."},
    {"role": "assistant", "content": "..."}
  ],
  "images": ["path/to/anchor_frame.png"]
}

Output JSONL follows ms-swift messages format, converting `mask_loss: true`
into `"loss": false` so corrupted draft turns (c_bad) do not contribute to SFT loss.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def convert_record(record: dict[str, Any]) -> dict[str, Any]:
    """Convert a single harness trajectory into an ms-swift training sample."""
    converted_messages: list[dict[str, Any]] = []
    for msg in record.get("messages", []):
        out_msg: dict[str, Any] = {
            "role": msg["role"],
            "content": msg.get("content", ""),
        }
        if "tool_calls" in msg:
            out_msg["tool_calls"] = msg["tool_calls"]
        if "tool_call_id" in msg:
            out_msg["tool_call_id"] = msg["tool_call_id"]
        if msg.get("mask_loss", False) or msg.get("loss") is False:
            out_msg["loss"] = False
        converted_messages.append(out_msg)

    out: dict[str, Any] = {"messages": converted_messages}
    if record.get("images"):
        out["images"] = list(record["images"])
    if record.get("tools"):
        out["tools"] = record["tools"]
    return out


def convert_file(input_path: Path, output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with input_path.open("r", encoding="utf-8") as fin, output_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            converted = convert_record(record)
            fout.write(json.dumps(converted, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert MotionTaste harness trajectories to ms-swift JSONL."
    )
    parser.add_argument("--input", type=Path, required=True, help="Raw trajectories JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Output ms-swift JSONL")
    args = parser.parse_args()

    n = convert_file(args.input, args.output)
    print(f"Converted {n} trajectories -> {args.output}")


if __name__ == "__main__":
    main()
