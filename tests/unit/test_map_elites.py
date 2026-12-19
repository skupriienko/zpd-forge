"""Unit tests for BWI-329 Elites-Grid."""

from __future__ import annotations

import pytest

from zpd_forge.map_elites import BehaviorDimension, ElitesGrid


def test_elites_insert_replaces_only_on_strict_improvement() -> None:
    grid = ElitesGrid(
        [
            BehaviorDimension("x", 0.0, 1.0, 5),
            BehaviorDimension("y", 0.0, 1.0, 5),
        ]
    )
    ok1, cell1 = grid.insert("a", fitness=0.5, features=[0.1, 0.1])
    ok2, cell2 = grid.insert("b", fitness=0.4, features=[0.1, 0.1])
    ok3, cell3 = grid.insert("c", fitness=0.8, features=[0.1, 0.1])

    assert ok1 is True
    assert ok2 is False
    assert ok3 is True
    assert cell1 == cell2 == cell3 == (0, 0)
    assert grid.filled_cells == 1
    assert grid.qd_score() == pytest.approx(0.8)
    assert grid.coverage() == pytest.approx(1 / 25)


def test_elites_deterministic_sampling() -> None:
    grid = ElitesGrid([BehaviorDimension("x", 0.0, 1.0, 10)])
    for i in range(5):
        grid.insert(f"item-{i}", fitness=0.1 * (i + 1), features=[i * 0.2 + 0.05])

    s1 = [e.item_id for e in grid.sample(seed=42, k=3)]
    s2 = [e.item_id for e in grid.sample(seed=42, k=3)]
    assert s1 == s2
    assert len(s1) == 3
