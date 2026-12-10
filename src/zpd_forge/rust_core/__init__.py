"""Rust-accelerated mathematical kernel with 1:1 pure-Python fallback."""

from __future__ import annotations

from .bridge import (
    beta_ucb_gittins_py,
    binary_entropy_py,
    call_worker,
    compute_beta_ucb_gittins,
    compute_grid_cell,
    compute_zpd_score,
    find_worker_binary,
    grid_cell_py,
    worker_ping,
    zpd_score_py,
)

__all__ = [
    "beta_ucb_gittins_py",
    "binary_entropy_py",
    "call_worker",
    "compute_beta_ucb_gittins",
    "compute_grid_cell",
    "compute_zpd_score",
    "find_worker_binary",
    "grid_cell_py",
    "worker_ping",
    "zpd_score_py",
]
