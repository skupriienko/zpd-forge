"""zpd-forge: Open-Ended ZPD Curriculum Generator, State-Invariant Explorer & R&D Compute Allocator."""

from __future__ import annotations

from .allocator import AllocationDecision, ArmState, GittinsAllocator
from .frontier import TaskCandidate, ZPDMutation, mutate_task_difficulty, select_frontier
from .map_elites import BehaviorDimension, EliteEntry, ElitesGrid
from .model_check import CheckResult, check_invariants

__version__ = "0.1.1"

BWI_LINEAGE: dict[str, dict[str, str]] = {
    "PROTO-V49-05": {
        "name": "zpd-forge",
        "role": "Open-Ended ZPD Curriculum Generator, State-Invariant Explorer & R&D Compute Allocator",
        "version": __version__,
    },
    "BWI-328": {
        "name": "ZPD-Frontier",
        "tier": "GREEN Top-5 ROI #5",
        "module": "zpd_forge.frontier",
        "role": "Vygotsky Zone-of-Proximal-Development task difficulty mutator targeting maximal Shannon binary entropy p in [0.35, 0.65]",
    },
    "BWI-329": {
        "name": "Elites-Grid",
        "tier": "BLUE",
        "module": "zpd_forge.map_elites",
        "role": "Deterministic N-dimensional MAP-Elites quality-diversity behavioral lattice tracking elite witnesses, coverage, and QD-score",
    },
    "BWI-330": {
        "name": "Invariant-BFS",
        "tier": "BLUE",
        "module": "zpd_forge.model_check",
        "role": "Bounded Kripke transition-system BFS checker detecting safety-invariant violations and deadlocks with shortest-path counterexample trace",
    },
    "BWI-331": {
        "name": "Gittins-R&D",
        "tier": "BLUE",
        "module": "zpd_forge.allocator",
        "role": "Beta-Bernoulli Bayesian UCB / Gittins-index dynamic compute & experiment budget allocator with stop-loss circuit breaker",
    },
}

__all__ = [
    "BWI_LINEAGE",
    "AllocationDecision",
    "ArmState",
    "BehaviorDimension",
    "CheckResult",
    "EliteEntry",
    "ElitesGrid",
    "GittinsAllocator",
    "TaskCandidate",
    "ZPDMutation",
    "__version__",
    "check_invariants",
    "mutate_task_difficulty",
    "select_frontier",
]
