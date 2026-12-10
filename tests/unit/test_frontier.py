"""Unit tests for BWI-328 ZPD-Frontier."""

from __future__ import annotations

import pytest

from zpd_forge.frontier import TaskCandidate, mutate_task_difficulty, select_frontier


def test_zpd_hold_in_sweet_spot() -> None:
    task = TaskCandidate("t-mid", difficulty=0.5, pass_rate=0.5)
    mut = mutate_task_difficulty(task)
    assert mut.in_zpd is True
    assert mut.action == "hold_zpd"
    assert mut.new_difficulty == 0.5
    assert mut.binary_entropy == pytest.approx(1.0, abs=1e-6)


def test_zpd_increases_difficulty_when_too_easy() -> None:
    task = TaskCandidate("t-easy", difficulty=0.4, pass_rate=0.9)
    mut = mutate_task_difficulty(task)
    assert mut.in_zpd is False
    assert mut.action == "increase_difficulty"
    assert mut.new_difficulty > mut.old_difficulty


def test_zpd_decreases_difficulty_when_too_hard() -> None:
    task = TaskCandidate("t-hard", difficulty=0.8, pass_rate=0.1)
    mut = mutate_task_difficulty(task)
    assert mut.in_zpd is False
    assert mut.action == "decrease_difficulty"
    assert mut.new_difficulty < mut.old_difficulty


def test_select_frontier_prioritizes_zpd_band() -> None:
    tasks = [
        TaskCandidate("easy", difficulty=0.2, pass_rate=0.95),
        TaskCandidate("sweet", difficulty=0.5, pass_rate=0.50),
        TaskCandidate("hard", difficulty=0.9, pass_rate=0.05),
    ]
    ranked = select_frontier(tasks, top_k=2)
    assert len(ranked) == 2
    assert ranked[0].task_id == "sweet"
