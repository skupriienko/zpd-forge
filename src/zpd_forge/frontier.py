"""BWI-328 [GREEN Top-5 ROI #5] ZPD-Frontier: Vygotsky ZPD curriculum difficulty mutator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .rust_core import compute_zpd_score

DEFAULT_ZPD_LOW = 0.35
DEFAULT_ZPD_HIGH = 0.65


@dataclass(frozen=True)
class TaskCandidate:
    """A curriculum task with current difficulty and observed pass rate."""

    task_id: str
    difficulty: float
    pass_rate: float
    attempts: int = 0
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ZPDMutation:
    """Deterministic difficulty mutation and ZPD entropy score for one task."""

    task_id: str
    old_difficulty: float
    new_difficulty: float
    pass_rate: float
    binary_entropy: float
    in_zpd: bool
    zpd_score: float
    action: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def mutate_task_difficulty(
    task: TaskCandidate,
    *,
    low: float = DEFAULT_ZPD_LOW,
    high: float = DEFAULT_ZPD_HIGH,
    step: float = 0.1,
    min_diff: float = 0.0,
    max_diff: float = 1.0,
    use_rust: bool = True,
) -> ZPDMutation:
    """Mutate task difficulty to steer pass_rate into the ZPD band [low, high]."""
    if not (0.0 <= low <= high <= 1.0):
        raise ValueError(f"Invalid ZPD band [{low}, {high}]")
    if step < 0.0:
        raise ValueError(f"step must be non-negative, got {step}")

    p = max(0.0, min(1.0, float(task.pass_rate)))
    h, in_zpd, score = compute_zpd_score(p, low=low, high=high, use_rust=use_rust)

    old_d = float(task.difficulty)
    if p > high:
        delta = step * (1.0 + (p - high))
        new_d = min(max_diff, round(old_d + delta, 6))
        action = "increase_difficulty"
    elif p < low:
        delta = step * (1.0 + (low - p))
        new_d = max(min_diff, round(old_d - delta, 6))
        action = "decrease_difficulty"
    else:
        new_d = round(max(min_diff, min(max_diff, old_d)), 6)
        action = "hold_zpd"

    return ZPDMutation(
        task_id=task.task_id,
        old_difficulty=round(old_d, 6),
        new_difficulty=new_d,
        pass_rate=round(p, 6),
        binary_entropy=round(h, 6),
        in_zpd=in_zpd,
        zpd_score=round(score, 6),
        action=action,
    )


def select_frontier(
    tasks: Sequence[TaskCandidate],
    *,
    low: float = DEFAULT_ZPD_LOW,
    high: float = DEFAULT_ZPD_HIGH,
    step: float = 0.1,
    top_k: int | None = None,
    use_rust: bool = True,
) -> list[ZPDMutation]:
    """Evaluate and rank tasks by ZPD priority (in-band + maximal binary entropy)."""
    mutations = [
        mutate_task_difficulty(t, low=low, high=high, step=step, use_rust=use_rust)
        for t in tasks
    ]
    mutations.sort(
        key=lambda m: (
            -m.zpd_score,
            -m.binary_entropy,
            abs(m.pass_rate - 0.5),
            m.task_id,
        )
    )
    if top_k is not None:
        return mutations[: max(0, top_k)]
    return mutations
