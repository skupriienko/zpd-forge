"""Integration tests for Rust/Python parity, CLI subcommands, and MCP server."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout

import pytest

from zpd_forge import BWI_LINEAGE, cli, mcp_server
from zpd_forge.rust_core import (
    beta_ucb_gittins_py,
    compute_beta_ucb_gittins,
    compute_grid_cell,
    compute_zpd_score,
    find_worker_binary,
    grid_cell_py,
    zpd_score_py,
)


def test_rust_python_parity() -> None:
    if find_worker_binary() is None:
        pytest.skip("Rust worker binary not built")
    for p in (0.0, 0.25, 0.35, 0.5, 0.65, 0.9, 1.0):
        assert compute_zpd_score(p, use_rust=True) == pytest.approx(
            zpd_score_py(p), abs=1e-9
        )
    assert compute_grid_cell([0.2, 0.7], [0.0, 0.0], [1.0, 1.0], [10, 10], use_rust=True) == grid_cell_py(
        [0.2, 0.7], [0.0, 0.0], [1.0, 1.0], [10, 10]
    )
    assert compute_beta_ucb_gittins(4.0, 2.0, 12.0, use_rust=True) == pytest.approx(
        beta_ucb_gittins_py(4.0, 2.0, 12.0), abs=1e-9
    )


def test_cli_lineage_doctor_and_subcommands() -> None:
    for argv in (
        ["--json", "lineage"],
        ["--json", "doctor"],
        ["--json", "frontier", "--pass-rate", "0.5"],
        ["--json", "elites", "--bins", "5"],
        ["--json", "check"],
        ["--json", "allocate", "--budget", "6"],
    ):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(argv)
        assert code == 0
        payload = json.loads(buf.getvalue())
        assert isinstance(payload, dict)

    assert set(BWI_LINEAGE.keys()) == {"PROTO-V49-05", "BWI-328", "BWI-329", "BWI-330", "BWI-331"}


def test_mcp_self_test_and_jsonrpc_dispatch() -> None:
    report = mcp_server.run_self_test()
    assert report["ok"] is True
    assert report["tools_tested"] == 6

    bad = mcp_server.handle_jsonrpc_request({"jsonrpc": "2.0", "id": 99, "method": "unknown/op"})
    assert "error" in bad
    assert bad["error"]["code"] == -32601
