"""Unit tests for BWI-330 Invariant-BFS."""

from __future__ import annotations

from zpd_forge.model_check import check_invariants


def test_bfs_finds_shortest_safety_counterexample() -> None:
    transitions = {
        "s0": ["s1", "s2"],
        "s1": ["s3"],
        "s2": ["bad"],
        "s3": ["bad"],
        "bad": ["s0"],
    }
    res = check_invariants(["s0"], transitions, lambda s: s != "bad")
    assert res.status == "VIOLATION"
    assert res.counterexample == ["s0", "s2", "bad"]
    assert res.violating_state == "bad"


def test_bfs_detects_deadlock() -> None:
    transitions = {"s0": ["s1"], "s1": []}
    res = check_invariants(["s0"], transitions, lambda _s: True, check_deadlock=True)
    assert res.status == "DEADLOCK"
    assert res.counterexample == ["s0", "s1"]


def test_bfs_safe_cyclic_system() -> None:
    transitions = {"s0": ["s1"], "s1": ["s0"]}
    res = check_invariants(["s0"], transitions, lambda _s: True)
    assert res.status == "SAFE"
    assert res.explored_states == 2
    assert res.counterexample is None
