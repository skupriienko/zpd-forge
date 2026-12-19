# zpd-forge

Open-ended ZPD curriculum generator, MAP-Elites quality-diversity explorer, bounded Kripke invariant checker, and Gittins-index R&D compute allocator (`PROTO-V49-05`).

Static evaluation suites waste compute on tasks that are already mastered or impossible, collapse into narrow solution modes, miss reachable safety violations, and burn budget on failing hypotheses. `zpd-forge` combines four deterministic primitives with a Pure Safe Rust (`#![forbid(unsafe_code)]`, zero external crates) JSON-over-stdio kernel and a 1:1 pure-Python fallback.

See [spec.md](spec.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the mathematical formulas, Rust-Python parity contract, and 6-tool Stdio MCP interface.

## BWI Lineage

| BWI ID | Component | Tier | Module | Role |
| :--- | :--- | :--- | :--- | :--- |
| **BWI-328** | ZPD-Frontier | GREEN Top-5 ROI #5 | `zpd_forge.frontier` | Vygotsky ZPD difficulty mutator targeting maximal Shannon binary entropy `p in [0.35, 0.65]` |
| **BWI-329** | Elites-Grid | BLUE | `zpd_forge.map_elites` | Deterministic N-dimensional MAP-Elites behavioral lattice tracking coverage and QD-score |
| **BWI-330** | Invariant-BFS | BLUE | `zpd_forge.model_check` | Bounded Kripke transition-system BFS checker with shortest-path counterexamples |
| **BWI-331** | Gittins-R&D | BLUE | `zpd_forge.allocator` | Beta-Bernoulli Bayesian UCB / Gittins-index compute allocator with stop-loss breaker |
| **PROTO-V49-05** | `zpd-forge` | Track-1 OSS | `zpd_forge` | Unified CLI, Python SDK, Pure Safe Rust worker, and 6-tool Stdio MCP server |

## Quickstart

```bash
cargo build --release -j 2 --manifest-path rust/Cargo.toml
pip install -e .
zpd-forge --json doctor
zpd-forge --json frontier --pass-rate 0.50 --difficulty 0.50
zpd-forge-mcp --self-test
```

## Runnable Examples

### CLI

```bash
zpd-forge --json lineage
zpd-forge --json elites --bins 10
zpd-forge --json check --max-depth 64
zpd-forge --json allocate --budget 10
```

### Python SDK

```python
from zpd_forge import (
    ArmState,
    BehaviorDimension,
    ElitesGrid,
    GittinsAllocator,
    TaskCandidate,
    check_invariants,
    select_frontier,
)

frontier = select_frontier([TaskCandidate("t1", difficulty=0.5, pass_rate=0.52)])
grid = ElitesGrid([BehaviorDimension("complexity", 0.0, 1.0, 5)])
grid.insert("sol-1", fitness=0.91, features=[0.2])
res = check_invariants(["s0"], {"s0": ["s1"], "s1": ["s0"]}, lambda s: s != "bad")
decisions = GittinsAllocator([ArmState("arm-a", alpha=5.0, beta=2.0)]).allocate(6.0)
```

### Stdio MCP JSON-RPC 2.0

```bash
zpd-forge-mcp --self-test
```

## Verification

```bash
cargo test -j 2 --manifest-path rust/Cargo.toml
pytest -q -W error tests
ruff check src tests examples
```

## When NOT to Use

- Do **not** use `zpd-forge` for static supervised datasets where curriculum difficulty and novelty archives are fixed.
- Do **not** use `zpd-forge` for unbounded SMT theorem proving on arbitrary-precision real arithmetic.
