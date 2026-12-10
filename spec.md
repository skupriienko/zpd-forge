# zpd-forge Specification (`PROTO-V49-05`)

## 1. Purpose

`zpd-forge` unifies four deterministic open-endedness and verification primitives into one zero-dependency Python package backed by a Pure Safe Rust (`#![forbid(unsafe_code)]`) JSON-over-stdio worker (`zpd-forge-worker`) with 1:1 pure-Python fallback:

1. **ZPD-Frontier (`BWI-328`)**: Steers curriculum task difficulty toward Vygotsky's Zone of Proximal Development ($p \in [0.35, 0.65]$), maximizing Shannon binary entropy $H(p) = -p \log_2 p - (1-p) \log_2(1-p)$.
2. **Elites-Grid (`BWI-329`)**: Maintains an $N$-dimensional MAP-Elites quality-diversity behavioral lattice tracking elite witnesses, coverage, and QD-score.
3. **Invariant-BFS (`BWI-330`)**: Executes bounded Kripke transition-system BFS to detect safety-invariant violations and deadlocks with shortest-path counterexample traces.
4. **Gittins-R&D (`BWI-331`)**: Allocates compute across Beta-Bernoulli bandit arms via Bayesian UCB / Gittins-index ranking with a stop-loss circuit breaker.

## 2. Rust-Python Parity Contract

- Both `rust/src/lib.rs` and `src/zpd_forge/rust_core/bridge.py` implement bit-compatible floating-point formulas for:
  - `binary_entropy(p)` and `zpd_score(p, low, high)`
  - `grid_cell(coords, mins, maxs, bins)`
  - `beta_ucb_gittins(alpha, beta, total_trials, c)`
- `bridge.py` invokes `zpd-forge-worker` with `shell=False` and `timeout=5.0`, falling back transparently to pure Python if the compiled binary is absent.

## 3. CLI & MCP Contract

- `zpd-forge`: `--json`, `lineage`, `doctor`, `frontier`, `elites`, `check`, `allocate`.
- `zpd-forge-mcp`: Stdio JSON-RPC 2.0 server exposing `zpd_frontier_mutate`, `zpd_elites_insert`, `zpd_model_check`, `zpd_allocate_budget`, `zpd_lineage`, and `zpd_doctor`, plus `--self-test`.
