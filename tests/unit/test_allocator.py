"""Unit tests for BWI-331 Gittins-R&D."""

from __future__ import annotations

import pytest

from zpd_forge.allocator import ArmState, GittinsAllocator


def test_allocator_conserves_budget_and_prefers_strong_arm() -> None:
    alloc = GittinsAllocator(
        [
            ArmState("strong", alpha=8.0, beta=2.0),
            ArmState("weak", alpha=2.0, beta=8.0),
        ]
    )
    decisions = alloc.allocate(total_budget=5.0, step_cost=1.0)
    by_id = {d.arm_id: d for d in decisions}
    assert sum(d.allocated_budget for d in decisions) == pytest.approx(5.0)
    assert by_id["strong"].allocated_budget > by_id["weak"].allocated_budget


def test_stop_loss_circuit_breaker_halts_failing_arm() -> None:
    alloc = GittinsAllocator(
        [ArmState("bad-arm"), ArmState("good-arm", alpha=5.0, beta=2.0)],
        max_consecutive_failures=3,
    )
    for _ in range(3):
        alloc.record_outcome("bad-arm", success=False, cost=1.0)

    assert alloc.arms["bad-arm"].halted is True
    decisions = alloc.allocate(total_budget=4.0, step_cost=1.0)
    by_id = {d.arm_id: d for d in decisions}
    assert by_id["bad-arm"].allocated_budget == 0.0
    assert by_id["good-arm"].allocated_budget == pytest.approx(4.0)
