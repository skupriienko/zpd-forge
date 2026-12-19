#!/usr/bin/env python3
"""Edge cases and fallback benchmark for zpd-forge."""
from __future__ import annotations

import time

from zpd_forge.rust_core.fallback import binary_entropy_py, zpd_score_py


def main() -> None:
    assert abs(binary_entropy_py(0.5) - 1.0) < 1e-9
    assert binary_entropy_py(0.0) == 0.0
    assert binary_entropy_py(1.0) == 0.0

    t0 = time.perf_counter()
    for i in range(1, 200):
        zpd_score_py((i % 99) / 100.0)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"200 ZPD scores computed in {dt_ms:.2f} ms")


if __name__ == "__main__":
    main()
