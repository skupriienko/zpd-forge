"""BWI-329 [BLUE] Elites-Grid: Deterministic N-dimensional MAP-Elites behavioral lattice."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .rust_core import compute_grid_cell


@dataclass(frozen=True)
class BehaviorDimension:
    """One axis of the N-dimensional MAP-Elites behavioral descriptor space."""

    name: str
    min_val: float
    max_val: float
    bins: int

    def __post_init__(self) -> None:
        if self.bins <= 0:
            raise ValueError(f"bins must be > 0 for dimension {self.name!r}")
        if self.max_val < self.min_val:
            raise ValueError(f"max_val < min_val for dimension {self.name!r}")


@dataclass(frozen=True)
class EliteEntry:
    """An elite witness occupying one discrete cell in the behavioral lattice."""

    item_id: str
    fitness: float
    features: tuple[float, ...]
    cell: tuple[int, ...]
    payload: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ElitesGrid:
    """Deterministic N-dimensional MAP-Elites quality-diversity archive."""

    def __init__(self, dimensions: Sequence[BehaviorDimension], *, use_rust: bool = True) -> None:
        if not dimensions:
            raise ValueError("ElitesGrid requires at least one BehaviorDimension")
        self.dimensions: tuple[BehaviorDimension, ...] = tuple(dimensions)
        self.use_rust = use_rust
        self._grid: dict[tuple[int, ...], EliteEntry] = {}

    @property
    def total_cells(self) -> int:
        return math.prod(d.bins for d in self.dimensions)

    @property
    def filled_cells(self) -> int:
        return len(self._grid)

    def map_features(self, features: Sequence[float]) -> tuple[int, ...]:
        """Map continuous feature vector to discrete N-dimensional cell index."""
        if len(features) != len(self.dimensions):
            raise ValueError(
                f"Expected {len(self.dimensions)} features, got {len(features)}"
            )
        cell = compute_grid_cell(
            [float(f) for f in features],
            [d.min_val for d in self.dimensions],
            [d.max_val for d in self.dimensions],
            [d.bins for d in self.dimensions],
            use_rust=self.use_rust,
        )
        if cell is None:
            raise ValueError("Invalid feature coordinates for ElitesGrid")
        return tuple(cell)

    def insert(
        self,
        item_id: str,
        fitness: float,
        features: Sequence[float],
        payload: dict[str, Any] | None = None,
    ) -> tuple[bool, tuple[int, ...]]:
        """Insert candidate if cell is empty or fitness strictly improves existing elite."""
        if not math.isfinite(fitness):
            raise ValueError("fitness must be finite")
        cell = self.map_features(features)
        existing = self._grid.get(cell)
        if existing is None or fitness > existing.fitness:
            self._grid[cell] = EliteEntry(
                item_id=item_id,
                fitness=float(fitness),
                features=tuple(float(f) for f in features),
                cell=cell,
                payload=payload,
            )
            return True, cell
        return False, cell

    def coverage(self) -> float:
        """Fraction of behavioral lattice cells occupied by an elite."""
        return len(self._grid) / self.total_cells

    def qd_score(self) -> float:
        """Sum of fitness values across all occupied elite cells."""
        return sum(entry.fitness for entry in self._grid.values())

    def elites(self) -> list[EliteEntry]:
        """Return all stored elites sorted deterministically by cell coordinates."""
        return [self._grid[cell] for cell in sorted(self._grid)]

    def sample(self, *, seed: int = 0, k: int = 1) -> list[EliteEntry]:
        """Deterministically sample up to k elites using a seeded PRNG."""
        ordered = self.elites()
        if not ordered or k <= 0:
            return []
        rng = random.Random(seed)  # nosec B311
        if k >= len(ordered):
            out = list(ordered)
            rng.shuffle(out)
            return out
        return rng.sample(ordered, k)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimensions": [asdict(d) for d in self.dimensions],
            "total_cells": self.total_cells,
            "filled_cells": self.filled_cells,
            "coverage": round(self.coverage(), 6),
            "qd_score": round(self.qd_score(), 6),
            "elites": [e.to_dict() for e in self.elites()],
        }
