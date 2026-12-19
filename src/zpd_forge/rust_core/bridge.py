"""Subprocess JSON-over-stdio bridge to zpd-forge-worker with 1:1 pure-Python fallback."""

from __future__ import annotations

import json
import math
import subprocess  # nosec B404
from pathlib import Path
from typing import Any

_BIN_NAME = "zpd-forge-worker"


def find_worker_binary() -> Path | None:
    """Locate the compiled zpd-forge-worker binary (release preferred, then debug)."""
    repo_root = Path(__file__).resolve().parents[3]
    for profile in ("release", "debug"):
        candidate = repo_root / "rust" / "target" / profile / _BIN_NAME
        if candidate.is_file():
            return candidate
    return None


def call_worker(payload: dict[str, Any], *, timeout: float = 5.0) -> dict[str, Any] | None:
    """Send a single JSON-over-stdio request to zpd-forge-worker with shell=False."""
    binary = find_worker_binary()
    if binary is None:
        return None
    try:
        proc = subprocess.run(  # nosec B603
            [str(binary)],
            input=json.dumps(payload, separators=(",", ":")) + "\n",
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=timeout,
            shell=False,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    line = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
    if not line:
        return None
    try:
        parsed = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or not parsed.get("ok"):
        return None
    return parsed


def binary_entropy_py(p: float) -> float:
    """Pure-Python Shannon binary entropy H(p) in bits, clamped to [0.0, 1.0]."""
    if not math.isfinite(p) or p <= 0.0 or p >= 1.0:
        return 0.0
    q = 1.0 - p
    h = -(p * math.log2(p) + q * math.log2(q))
    return max(0.0, min(1.0, h))


def zpd_score_py(p: float, low: float = 0.35, high: float = 0.65) -> tuple[float, bool, float]:
    """Pure-Python ZPD score matching Rust zpd_score()."""
    h = binary_entropy_py(p)
    in_zpd = math.isfinite(p) and low <= p <= high
    score = h if in_zpd else h * 0.5
    return h, in_zpd, score


def grid_cell_py(
    coords: list[float],
    mins: list[float],
    maxs: list[float],
    bins: list[int],
) -> list[int] | None:
    """Pure-Python N-dimensional lattice bin mapper matching Rust grid_cell()."""
    n = len(coords)
    if n == 0 or len(mins) != n or len(maxs) != n or len(bins) != n:
        return None
    out: list[int] = []
    for i in range(n):
        b = bins[i]
        if b <= 0 or not (
            math.isfinite(coords[i]) and math.isfinite(mins[i]) and math.isfinite(maxs[i])
        ):
            return None
        span = maxs[i] - mins[i]
        norm = 0.0 if span <= 0.0 else max(0.0, min(1.0, (coords[i] - mins[i]) / span))
        idx = math.floor(norm * b)
        if idx >= b:
            idx = b - 1
        out.append(idx)
    return out


def beta_ucb_gittins_py(
    alpha: float,
    beta: float,
    total_trials: float,
    c: float = 1.4,
) -> tuple[float, float, float]:
    """Pure-Python Beta-Bernoulli Bayesian UCB / Gittins-index matching Rust."""
    a = alpha if alpha > 0.0 and math.isfinite(alpha) else 1.0
    b = beta if beta > 0.0 and math.isfinite(beta) else 1.0
    total = a + b
    mean = a / total
    var = (a * b) / (total * total * (total + 1.0))
    std = math.sqrt(max(0.0, var))
    t = max(total_trials, math.e)
    index = mean + c * std * math.sqrt(math.log(t))
    return mean, std, index


def compute_zpd_score(
    p: float,
    low: float = 0.35,
    high: float = 0.65,
    *,
    use_rust: bool = True,
) -> tuple[float, bool, float]:
    """Compute (entropy, in_zpd, zpd_score) via Rust worker or Python fallback."""
    if use_rust:
        res = call_worker({"op": "entropy", "p": p, "low": low, "high": high})
        if res is not None:
            return float(res["entropy"]), bool(res["in_zpd"]), float(res["zpd_score"])
    return zpd_score_py(p, low, high)


def compute_grid_cell(
    coords: list[float],
    mins: list[float],
    maxs: list[float],
    bins: list[int],
    *,
    use_rust: bool = True,
) -> list[int] | None:
    """Map coordinates to discrete lattice cell via Rust worker or Python fallback."""
    if use_rust:
        res = call_worker(
            {"op": "cell", "coords": coords, "mins": mins, "maxs": maxs, "bins": bins}
        )
        if res is not None and isinstance(res.get("cell"), list):
            return [int(v) for v in res["cell"]]
    return grid_cell_py(coords, mins, maxs, bins)


def compute_beta_ucb_gittins(
    alpha: float,
    beta: float,
    total_trials: float,
    c: float = 1.4,
    *,
    use_rust: bool = True,
) -> tuple[float, float, float]:
    """Compute (mean, std, gittins_index) via Rust worker or Python fallback."""
    if use_rust:
        res = call_worker(
            {"op": "gittins", "alpha": alpha, "beta": beta, "total_trials": total_trials, "c": c}
        )
        if res is not None:
            return float(res["mean"]), float(res["std"]), float(res["index"])
    return beta_ucb_gittins_py(alpha, beta, total_trials, c)


def worker_ping() -> dict[str, Any] | None:
    """Ping the Rust worker binary if available."""
    return call_worker({"op": "ping"})
