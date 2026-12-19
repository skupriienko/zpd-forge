"""Targeted mutation-killing tests across all 4 algorithmic modules."""

from __future__ import annotations

import pytest

from zpd_forge.allocator import ArmState, GittinsAllocator
from zpd_forge.frontier import TaskCandidate, mutate_task_difficulty
from zpd_forge.map_elites import BehaviorDimension, ElitesGrid
from zpd_forge.model_check import check_invariants


def test_mutation_kill_zpd_boundaries() -> None:
    # Exact boundary points 0.35 and 0.65 must be inside ZPD.
    low_edge = mutate_task_difficulty(TaskCandidate("lo", 0.5, 0.35), use_rust=False)
    high_edge = mutate_task_difficulty(TaskCandidate("hi", 0.5, 0.65), use_rust=False)
    below = mutate_task_difficulty(TaskCandidate("below", 0.5, 0.349), use_rust=False)
    above = mutate_task_difficulty(TaskCandidate("above", 0.5, 0.651), use_rust=False)

    assert low_edge.in_zpd is True and low_edge.action == "hold_zpd"
    assert high_edge.in_zpd is True and high_edge.action == "hold_zpd"
    assert below.in_zpd is False and below.action == "decrease_difficulty"
    assert above.in_zpd is False and above.action == "increase_difficulty"


def test_mutation_kill_elites_equal_fitness_does_not_replace() -> None:
    grid = ElitesGrid([BehaviorDimension("x", 0.0, 1.0, 2)], use_rust=False)
    assert grid.insert("first", 0.5, [0.1])[0] is True
    assert grid.insert("tie", 0.5, [0.1])[0] is False
    assert grid.elites()[0].item_id == "first"


def test_mutation_kill_bfs_depth_bound_respected() -> None:
    transitions = {"s0": ["s1"], "s1": ["s2"], "s2": ["bad"], "bad": []}
    shallow = check_invariants(
        ["s0"], transitions, lambda s: s != "bad", max_depth=1, check_deadlock=False
    )
    deep = check_invariants(
        ["s0"], transitions, lambda s: s != "bad", max_depth=3, check_deadlock=False
    )
    assert shallow.status == "SAFE"
    assert deep.status == "VIOLATION"
    assert deep.counterexample == ["s0", "s1", "s2", "bad"]


def test_mutation_kill_allocator_stop_loss_mean_threshold() -> None:
    alloc = GittinsAllocator(
        [ArmState("a", alpha=1.0, beta=1.0)],
        max_consecutive_failures=10,
        stop_loss_mean=0.25,
        min_probe_budget=3.0,
        use_rust=False,
    )
    # 3 failures -> alpha=1, beta=4, mean=0.2 < 0.25, spent=3.0 >= 3.0 -> halts.
    alloc.record_outcome("a", success=False, cost=1.0)
    alloc.record_outcome("a", success=False, cost=1.0)
    assert alloc.arms["a"].halted is False
    alloc.record_outcome("a", success=False, cost=1.0)
    assert alloc.arms["a"].halted is True
    assert pytest.approx(alloc.arms["a"].spent) == 3.0
