import pytest

from motiontaste.rewards import compute_hybrid_reward, compute_score


def test_gate_failed_returns_zero() -> None:
    res = compute_hybrid_reward(gate_passed=False, task_score=1.0, aesthetic_score=1.0)
    assert res.total_reward == 0.0
    assert res.gate_passed is False


def test_gate_passed_boundaries() -> None:
    low = compute_hybrid_reward(gate_passed=True, task_score=0.0, aesthetic_score=0.0)
    assert low.total_reward == 0.5

    high = compute_hybrid_reward(gate_passed=True, task_score=1.0, aesthetic_score=1.0)
    assert high.total_reward == 1.0

    mid = compute_hybrid_reward(gate_passed=True, task_score=0.8, aesthetic_score=0.6)
    assert mid.total_reward == pytest.approx(0.85)


def test_invalid_scores_raise() -> None:
    with pytest.raises(ValueError):
        compute_hybrid_reward(gate_passed=True, task_score=1.2, aesthetic_score=0.5)
    with pytest.raises(ValueError):
        compute_hybrid_reward(gate_passed=True, task_score=0.5, aesthetic_score=-0.1)


def test_verl_compute_score_entrypoint() -> None:
    assert compute_score("motiontaste", "", extra_info={"gate_passed": False}) == 0.0
    score = compute_score(
        "motiontaste",
        "",
        extra_info={"gate_passed": True, "task_score": 1.0, "aesthetic_score": 0.5},
    )
    assert score == pytest.approx(0.875)
