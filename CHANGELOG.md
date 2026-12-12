# Changelog

## [0.1.1] - 2026-12-12

### Changed
- Standardized CI matrix, packaging floors, 5-tier smoke tests, and release hygiene.

## 0.1.0 (2026-12-10)

- Initial standalone OSS release of `zpd-forge` (`PROTO-V49-05`).
- `frontier` (`BWI-328`): Vygotsky Zone-of-Proximal-Development task difficulty mutator targeting maximal Shannon binary entropy `p in [0.35, 0.65]`.
- `map_elites` (`BWI-329`): Deterministic N-dimensional MAP-Elites quality-diversity behavioral lattice.
- `model_check` (`BWI-330`): Bounded Kripke transition-system BFS checker for safety invariants and deadlocks with shortest-path counterexamples.
- `allocator` (`BWI-331`): Beta-Bernoulli Bayesian UCB / Gittins-index dynamic compute allocator with stop-loss circuit breaker.
- Pure Safe Rust (`#![forbid(unsafe_code)]`, 0 external crates) `zpd-forge-worker` JSON-over-stdio binary with 1:1 pure-Python fallback.
- CLI (`zpd-forge`) with `--json`, `lineage`, `doctor`, and 4 algorithmic subcommands, plus 6-tool Stdio JSON-RPC 2.0 MCP server (`zpd-forge-mcp --self-test`).
