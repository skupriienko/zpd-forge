"""Adversarial / fuzz boundary tests for zpd-forge."""

from __future__ import annotations

import math

import pytest

from zpd_forge.frontier import TaskCandidate, mutate_task_difficulty
from zpd_forge.map_elites import BehaviorDimension, ElitesGrid
from zpd_forge.mcp_server import handle_jsonrpc_request
from zpd_forge.model_check import check_invariants
from zpd_forge.rust_core import binary_entropy_py


def test_fuzz_extreme_entropy_inputs() -> None:
    for bad_p in (-10.0, -0.0, 1.0, 1.5, float("nan"), float("inf"), float("-inf")):
        h = binary_entropy_py(bad_p)
        assert 0.0 <= h <= 1.0
        assert math.isfinite(h)

    m = mutate_task_difficulty(TaskCandidate("clamp", 0.5, 99.0), use_rust=False)
    assert m.pass_rate == 1.0
    assert m.action == "increase_difficulty"


def test_fuzz_elites_rejects_non_finite_and_mismatched_dims() -> None:
    grid = ElitesGrid([BehaviorDimension("x", 0.0, 1.0, 4)], use_rust=False)
    with pytest.raises(ValueError):
        grid.insert("nan-item", float("nan"), [0.5])
    with pytest.raises(ValueError):
        grid.insert("dim-mismatch", 1.0, [0.5, 0.5])


def test_fuzz_bfs_empty_and_bound_reached() -> None:
    empty = check_invariants([], {}, lambda _s: True)
    assert empty.status == "SAFE"
    assert empty.explored_states == 0

    chain = {f"s{i}": [f"s{i + 1}"] for i in range(50)}
    bounded = check_invariants(["s0"], chain, lambda _s: True, max_states=5)
    assert bounded.status == "BOUND_REACHED"


def test_fuzz_mcp_invalid_tool_returns_jsonrpc_error() -> None:
    resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        }
    )
    assert resp["error"]["code"] == -32602
