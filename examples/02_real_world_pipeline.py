#!/usr/bin/env python3
"""Real-world R&D curriculum and allocation pipeline for zpd-forge."""
from __future__ import annotations

from zpd_forge import (
    ArmState,
    BehaviorDimension,
    ElitesGrid,
    GittinsAllocator,
    TaskCandidate,
    check_invariants,
    select_frontier,
)


def main() -> None:
    frontier = select_frontier([
        TaskCandidate("trivial", difficulty=0.1, pass_rate=0.98),
        TaskCandidate("sweet-spot", difficulty=0.55, pass_rate=0.50),
        TaskCandidate("impossible", difficulty=0.95, pass_rate=0.02),
    ])
    grid = ElitesGrid([BehaviorDimension("x", 0.0, 1.0, 4), BehaviorDimension("y", 0.0, 1.0, 4)])
    grid.insert("cand-a", fitness=0.82, features=[0.3, 0.7])
    kripke = check_invariants(["init"], {"init": ["ok"], "ok": ["ok"]}, lambda s: s in {"init", "ok"})
    alloc = GittinsAllocator([ArmState("exploit", alpha=8.0, beta=2.0), ArmState("explore", alpha=2.0, beta=2.0)])
    budget = alloc.allocate(total_budget=4.0, step_cost=1.0)
    print("Top frontier:", frontier[0].task_id, "Coverage:", grid.coverage(), "Kripke:", kripke.status, "Arms:", len(budget))


if __name__ == "__main__":
    main()
