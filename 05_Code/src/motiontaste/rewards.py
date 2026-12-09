"""MotionTaste hybrid reward computation and verl reward entrypoint.

Reward definition (aligned with paper Section 5 / Abstract):
- If verifiable acceptance gate (or cross-segment join gate) fails: R = 0.0
- If gate passes: R = 0.5 + 0.25 * T + 0.25 * A
  where:
    T in [0, 1]: task checklist satisfaction rate (meta.checks)
    A in [0, 1]: intra-group pairwise aesthetic win rate
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RewardBreakdown:
    """Structured reward components for logging and RL optimization."""

    gate_passed: bool
    task_score: float
    aesthetic_score: float
    total_reward: float


def _clamp_unit(value: float, name: str) -> float:
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return float(value)


def compute_hybrid_reward(
    *,
    gate_passed: bool,
    task_score: float = 0.0,
    aesthetic_score: float = 0.0,
) -> RewardBreakdown:
    """Compute MotionTaste hybrid reward: 0 if gate fails, else 0.5 + 0.25*T + 0.25*A."""
    t_val = _clamp_unit(task_score, "task_score")
    a_val = _clamp_unit(aesthetic_score, "aesthetic_score")

    if not gate_passed:
        return RewardBreakdown(
            gate_passed=False,
            task_score=t_val,
            aesthetic_score=a_val,
            total_reward=0.0,
        )

    total = 0.5 + 0.25 * t_val + 0.25 * a_val
    return RewardBreakdown(
        gate_passed=True,
        task_score=t_val,
        aesthetic_score=a_val,
        total_reward=round(total, 6),
    )


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any = None,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """verl custom_reward_function entrypoint.

    Expects harness verification metadata inside `extra_info`:
      - gate_passed (bool): whether static + DOM/pixel + join_diff checks passed
      - task_score (float, optional): checklist pass rate T in [0, 1]
      - aesthetic_score (float, optional): pairwise comparison score A in [0, 1]
    """
    _ = (data_source, solution_str, ground_truth)
    info = extra_info or {}
    breakdown = compute_hybrid_reward(
        gate_passed=bool(info.get("gate_passed", False)),
        task_score=float(info.get("task_score", 0.0)),
        aesthetic_score=float(info.get("aesthetic_score", 0.0)),
    )
    return breakdown.total_reward
