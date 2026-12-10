# zpd-forge Architecture

## Overview

`zpd-forge` (`PROTO-V49-05`) is structured as a thin, zero-dependency Python orchestration layer over a Pure Safe Rust (`#![forbid(unsafe_code)]`, 0 external crates) mathematical kernel.

```text
+-------------------------------------------------------------------+
|  CLI (zpd-forge)  |  MCP JSON-RPC 2.0 (zpd-forge-mcp)  |  SDK API |
+-------------------------------------------------------------------+
         |                     |                     |
         v                     v                     v
+-------------------------------------------------------------------+
|  frontier (BWI-328) | map_elites (BWI-329) | model_check (BWI-330)|
|  allocator (BWI-331)                                              |
+-------------------------------------------------------------------+
         |
         v
+-------------------------------------------------------------------+
|  rust_core/bridge.py (shell=False, timeout=5s, 1:1 Python fallback)|
+-------------------------------------------------------------------+
         |
         v (when compiled)
+-------------------------------------------------------------------+
|  rust/target/release/zpd-forge-worker (JSON-over-stdio, 0 crates) |
+-------------------------------------------------------------------+
```

## Module Responsibilities

- `frontier.py` (`BWI-328`): Evaluates task pass rates against `[0.35, 0.65]`, computes binary entropy $H(p)$, mutates task difficulty up/down, and ranks the curriculum frontier.
- `map_elites.py` (`BWI-329`): Maps $N$-dimensional continuous behavioral descriptors into discrete lattice cells, retains strictly superior elites, and reports coverage and QD-score.
- `model_check.py` (`BWI-330`): Performs bounded breadth-first search over Kripke transition systems, returning the shortest counterexample trace on safety violations or deadlocks.
- `allocator.py` (`BWI-331`): Updates Beta-Bernoulli posteriors, trips stop-loss circuit breakers on persistent failure, and distributes compute via batch Bayesian UCB / Gittins-index Kriging-believer updates.
