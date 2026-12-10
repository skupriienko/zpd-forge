"""BWI-331 [BLUE] Gittins-R&D: Beta-Bernoulli Bayesian UCB / Gittins-index compute allocator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .rust_core import compute_beta_ucb_gittins


@dataclass
class ArmState:
    """Beta-Bernoulli posterior and stop-loss state for one R&D experiment arm."""

    arm_id: str
    alpha: float = 1.0
    beta: float = 1.0
    spent: float = 0.0
    consecutive_failures: int = 0
    halted: bool = False
    halt_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AllocationDecision:
    """Budget allocation decision and Bayesian UCB / Gittins metrics for one arm."""

    arm_id: str
    allocated_budget: float
    gittins_index: float
    posterior_mean: float
    posterior_std: float
    halted: bool
    halt_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GittinsAllocator:
    """Dynamic R&D compute & experiment budget allocator with stop-loss circuit breaker."""

    def __init__(
        self,
        arms: Sequence[ArmState] | None = None,
        *,
        c: float = 1.4,
        max_consecutive_failures: int = 5,
        stop_loss_mean: float = 0.2,
        min_probe_budget: float = 3.0,
        use_rust: bool = True,
    ) -> None:
        if max_consecutive_failures <= 0:
            raise ValueError("max_consecutive_failures must be > 0")
        self.arms: dict[str, ArmState] = {a.arm_id: a for a in (arms or [])}
        self.c = float(c)
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.stop_loss_mean = float(stop_loss_mean)
        self.min_probe_budget = float(min_probe_budget)
        self.use_rust = use_rust

    def add_arm(self, arm: ArmState) -> None:
        self.arms[arm.arm_id] = arm

    def record_outcome(self, arm_id: str, success: bool, *, cost: float = 1.0) -> ArmState:
        """Update posterior and evaluate stop-loss circuit breaker."""
        if arm_id not in self.arms:
            raise KeyError(f"Unknown arm_id: {arm_id!r}")
        arm = self.arms[arm_id]
        arm.spent += max(0.0, float(cost))
        if success:
            arm.alpha += 1.0
            arm.consecutive_failures = 0
        else:
            arm.beta += 1.0
            arm.consecutive_failures += 1

        mean = arm.alpha / (arm.alpha + arm.beta)
        if arm.consecutive_failures >= self.max_consecutive_failures:
            arm.halted = True
            arm.halt_reason = f"consecutive_failures>={self.max_consecutive_failures}"
        elif arm.spent >= self.min_probe_budget and mean < self.stop_loss_mean:
            arm.halted = True
            arm.halt_reason = f"posterior_mean={mean:.3f}<{self.stop_loss_mean:.3f}"
        return arm

    def allocate(self, total_budget: float, *, step_cost: float = 1.0) -> list[AllocationDecision]:
        """Allocate total_budget across active arms via batch Bayesian UCB / Gittins index."""
        if total_budget < 0.0:
            raise ValueError("total_budget must be >= 0")
        if step_cost <= 0.0:
            raise ValueError("step_cost must be > 0")
        if not self.arms:
            return []

        # Virtual counts for batch UCB allocation (shrinks variance as budget is assigned).
        virt: dict[str, tuple[float, float]] = {
            aid: (arm.alpha, arm.beta) for aid, arm in self.arms.items()
        }
        alloc: dict[str, float] = {aid: 0.0 for aid in self.arms}
        total_trials = sum(a.alpha + a.beta for a in self.arms.values())

        remaining = float(total_budget)
        while remaining > 1e-9:
            chunk = min(step_cost, remaining)
            active_ids = sorted(aid for aid, arm in self.arms.items() if not arm.halted)
            if not active_ids:
                break

            best_id = ""
            best_idx = float("-inf")
            for aid in active_ids:
                a, b = virt[aid]
                _, _, idx = compute_beta_ucb_gittins(
                    a, b, total_trials, c=self.c, use_rust=self.use_rust
                )
                if idx > best_idx:
                    best_idx = idx
                    best_id = aid

            alloc[best_id] += chunk
            a, b = virt[best_id]
            mean = a / (a + b)
            # Kriging-believer pseudo-update preserves mean while shrinking uncertainty.
            virt[best_id] = (a + mean, b + (1.0 - mean))
            total_trials += 1.0
            remaining -= chunk

        decisions: list[AllocationDecision] = []
        base_trials = sum(a.alpha + a.beta for a in self.arms.values())
        for aid in sorted(self.arms):
            arm = self.arms[aid]
            mean, std, idx = compute_beta_ucb_gittins(
                arm.alpha, arm.beta, base_trials, c=self.c, use_rust=self.use_rust
            )
            decisions.append(
                AllocationDecision(
                    arm_id=aid,
                    allocated_budget=round(alloc[aid], 6),
                    gittins_index=round(idx, 6),
                    posterior_mean=round(mean, 6),
                    posterior_std=round(std, 6),
                    halted=arm.halted,
                    halt_reason=arm.halt_reason,
                )
            )
        decisions.sort(key=lambda d: (-d.allocated_budget, -d.gittins_index, d.arm_id))
        return decisions
