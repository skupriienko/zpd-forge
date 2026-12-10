"""Hypothesis property-based tests for zpd-forge invariants."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from zpd_forge.allocator import ArmState, GittinsAllocator
from zpd_forge.frontier import TaskCandidate, mutate_task_difficulty
from zpd_forge.map_elites import BehaviorDimension, ElitesGrid


@settings(max_examples=40)
@given(p=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
def test_entropy_symmetry_and_bounds(p: float) -> None:
    m1 = mutate_task_difficulty(TaskCandidate("a", 0.5, p), use_rust=False)
    m2 = mutate_task_difficulty(TaskCandidate("b", 0.5, 1.0 - p), use_rust=False)
    assert 0.0 <= m1.binary_entropy <= 1.0
    assert m1.binary_entropy == pytest.approx(m2.binary_entropy, abs=1e-5)


@settings(max_examples=30)
@given(
    pts=st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=15,
    )
)
def test_map_elites_coverage_and_qd_monotonicity(pts: list[tuple[float, float, float]]) -> None:
    grid = ElitesGrid(
        [BehaviorDimension("x", 0.0, 1.0, 4), BehaviorDimension("y", 0.0, 1.0, 4)],
        use_rust=False,
    )
    prev_cov = 0.0
    prev_qd = 0.0
    for idx, (x, y, fit) in enumerate(pts):
        grid.insert(f"p-{idx}", fitness=fit, features=[x, y])
        assert grid.coverage() >= prev_cov
        assert grid.qd_score() >= prev_qd - 1e-12
        prev_cov = grid.coverage()
        prev_qd = grid.qd_score()
    assert math.isclose(grid.coverage(), grid.filled_cells / 16.0)


@settings(max_examples=25)
@given(budget=st.floats(min_value=0.0, max_value=20.0, allow_nan=False, allow_infinity=False))
def test_allocator_budget_conservation(budget: float) -> None:
    alloc = GittinsAllocator(
        [ArmState("a", alpha=3.0, beta=2.0), ArmState("b", alpha=2.0, beta=3.0)],
        use_rust=False,
    )
    decisions = alloc.allocate(total_budget=budget, step_cost=0.5)
    assert sum(d.allocated_budget for d in decisions) == pytest.approx(budget, abs=1e-4)
