"""verl reward manager: connects verl to group.py and reward.py.

verl asks for the reward of one rollout as soon as it ends. Every rollout of a brief
is held here until its whole group has ended, so the group must be judged in one
process: reward.num_workers=1.

Settings come from the environment: MOTION_RL_JUDGE (reward judge, required),
MOTION_RL_OPPONENTS (comparisons per movie, default all) and MOTION_RL_JUDGE_JOBS
(groups judged at once, default 8).
"""

import json
import os
from functools import partial

from motion1000.rl import group, reward
from posttraining.files import require
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase


class GroupRewardManager(RewardManagerBase):
    def __init__(self, config, tokenizer, compute_score, **kwargs):
        super().__init__(config, tokenizer, compute_score)
        require(
            config.reward.num_workers == 1,
            "Set reward.num_workers=1: a group is judged in one process",
        )
        opponents = os.environ.get("MOTION_RL_OPPONENTS")
        self.groups = group.Groups(
            config.actor_rollout_ref.rollout.n,
            group.Guard(
                partial(
                    group.score,
                    ask=reward.judge(os.environ.get("MOTION_RL_JUDGE")),
                    opponents=int(opponents) if opponents else None,
                )
            ),
            jobs=int(os.environ.get("MOTION_RL_JUDGE_JOBS", "8")),
        )

    async def run_single(self, data):
        item = data[-1:][0].non_tensor_batch
        info, fields = item["extra_info"], item["tool_extra_fields"]
        member = {
            "task": json.loads(info["task"]),
            "directory": fields["directory"],
            "stop": fields["stop"],
            "state": fields["state"],
            "error": fields["error"],
        }
        row = await self.groups.join(info["task_id"], member)
        return {
            "reward_score": row["reward"],
            "reward_extra_info": {
                "delivered": float(row["delivered"]),
                "progress": float(row.get("progress", 0.0)),
                "checklist": float(row.get("checklist", 0.0)),
                "preference": float(row.get("preference", 0.0)),
                "skipped": float(bool(row["skipped"])),
            },
        }
