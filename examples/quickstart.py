"""End-to-end quickstart for zpd-forge (PROTO-V49-05)."""

from __future__ import annotations

from zpd_forge import (
    BWI_LINEAGE,
    ArmState,
    BehaviorDimension,
    ElitesGrid,
    GittinsAllocator,
    TaskCandidate,
    check_invariants,
    select_frontier,
)


def main() -> None:
    print("Lineage keys:", ", ".join(BWI_LINEAGE.keys()))

    # 1. BWI-328: ZPD-Frontier curriculum mutation
    tasks = [
        TaskCandidate("easy-arith", difficulty=0.2, pass_rate=0.92),
        TaskCandidate("zpd-logic", difficulty=0.5, pass_rate=0.52),
        TaskCandidate("hard-proof", difficulty=0.9, pass_rate=0.10),
    ]
    frontier = select_frontier(tasks)
    print("Top ZPD task:", frontier[0].task_id, "entropy:", frontier[0].binary_entropy)

    # 2. BWI-329: Elites-Grid quality-diversity lattice
    grid = ElitesGrid(
        [
            BehaviorDimension("complexity", 0.0, 1.0, 5),
            BehaviorDimension("novelty", 0.0, 1.0, 5),
        ]
    )
    grid.insert("sol-1", fitness=0.75, features=[0.2, 0.3])
    grid.insert("sol-2", fitness=0.91, features=[0.2, 0.3])
    grid.insert("sol-3", fitness=0.68, features=[0.8, 0.9])
    print("Elites coverage:", grid.coverage(), "QD-score:", grid.qd_score())

    # 3. BWI-330: Invariant-BFS bounded Kripke check
    transitions = {"s0": ["s1", "s2"], "s1": ["s0"], "s2": ["err"], "err": []}
    res = check_invariants(["s0"], transitions, lambda s: s != "err")
    print("Model check:", res.status, "counterexample:", res.counterexample)

    # 4. BWI-331: Gittins-R&D compute allocator
    alloc = GittinsAllocator(
        [
            ArmState("arm-a", alpha=6.0, beta=2.0),
            ArmState("arm-b", alpha=2.0, beta=3.0),
        ]
    )
    decisions = alloc.allocate(total_budget=6.0, step_cost=1.0)
    print("Budget allocation:", [(d.arm_id, d.allocated_budget) for d in decisions])


if __name__ == "__main__":
    main()
