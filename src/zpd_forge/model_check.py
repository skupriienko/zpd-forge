"""BWI-330 [BLUE] Invariant-BFS: Bounded Kripke transition-system safety & deadlock checker."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a bounded Kripke BFS model check."""

    status: str  # "SAFE" | "VIOLATION" | "DEADLOCK" | "BOUND_REACHED"
    explored_states: int
    max_depth_reached: int
    counterexample: list[str] | None
    violating_state: str | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_invariants(
    initial_states: Sequence[str],
    transitions: Mapping[str, Sequence[str]] | Callable[[str], Sequence[str]],
    invariant: Callable[[str], bool],
    *,
    max_depth: int = 64,
    max_states: int = 10_000,
    check_deadlock: bool = True,
) -> CheckResult:
    """Run bounded BFS over a Kripke transition system for safety & deadlock violations."""
    if max_depth < 0:
        raise ValueError("max_depth must be >= 0")
    if max_states <= 0:
        raise ValueError("max_states must be > 0")
    if not initial_states:
        return CheckResult(
            status="SAFE",
            explored_states=0,
            max_depth_reached=0,
            counterexample=None,
            violating_state=None,
            reason="No initial states provided.",
        )

    def next_states(state: str) -> Sequence[str]:
        if callable(transitions):
            return transitions(state)
        return transitions.get(state, ())

    visited: set[str] = set()
    queue: deque[tuple[str, list[str]]] = deque()
    for init in initial_states:
        if init not in visited:
            visited.add(init)
            queue.append((init, [init]))

    explored = 0
    deepest = 0

    while queue:
        state, trace = queue.popleft()
        depth = len(trace) - 1
        explored += 1
        deepest = max(deepest, depth)

        if not invariant(state):
            return CheckResult(
                status="VIOLATION",
                explored_states=explored,
                max_depth_reached=deepest,
                counterexample=trace,
                violating_state=state,
                reason=f"Safety invariant violated at state {state!r} (depth {depth}).",
            )

        outgoing = list(next_states(state))
        if check_deadlock and not outgoing:
            return CheckResult(
                status="DEADLOCK",
                explored_states=explored,
                max_depth_reached=deepest,
                counterexample=trace,
                violating_state=state,
                reason=f"Deadlock at state {state!r} (0 outgoing transitions at depth {depth}).",
            )

        if depth >= max_depth:
            continue

        for nxt in outgoing:
            if nxt in visited:
                continue
            if len(visited) >= max_states:
                return CheckResult(
                    status="BOUND_REACHED",
                    explored_states=explored,
                    max_depth_reached=deepest,
                    counterexample=None,
                    violating_state=None,
                    reason=f"State bound max_states={max_states} reached before exhaustion.",
                )
            visited.add(nxt)
            queue.append((nxt, [*trace, nxt]))

    return CheckResult(
        status="SAFE",
        explored_states=explored,
        max_depth_reached=deepest,
        counterexample=None,
        violating_state=None,
        reason="All reachable states within bounds satisfy safety invariants.",
    )
