"""6-tool zero-dependency Stdio JSON-RPC 2.0 MCP server for zpd-forge."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from . import BWI_LINEAGE, __version__
from .allocator import ArmState, GittinsAllocator
from .frontier import TaskCandidate, select_frontier
from .map_elites import BehaviorDimension, ElitesGrid
from .model_check import check_invariants
from .rust_core import find_worker_binary, worker_ping

MAX_MCP_CHARS = 8000

MCP_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "zpd_frontier_mutate",
        "description": "Evaluate and mutate task difficulties toward maximal Shannon binary entropy p in [0.35, 0.65].",
    },
    {
        "name": "zpd_elites_insert",
        "description": "Insert candidate solutions into an N-dimensional MAP-Elites behavioral lattice and compute coverage/QD-score.",
    },
    {
        "name": "zpd_model_check",
        "description": "Run bounded Kripke transition-system BFS for safety-invariant violations and deadlocks.",
    },
    {
        "name": "zpd_allocate_budget",
        "description": "Allocate R&D compute budget across Beta-Bernoulli bandit arms with stop-loss circuit breaker.",
    },
    {
        "name": "zpd_lineage",
        "description": "Return BWI-328..331 -> PROTO-V49-05 architectural lineage metadata.",
    },
    {
        "name": "zpd_doctor",
        "description": "Report Python runtime, Pure Safe Rust worker availability, and parity status.",
    },
)


def _bound_output(payload: Any) -> str:
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if len(text) <= MAX_MCP_CHARS:
        return text
    return text[: MAX_MCP_CHARS - 20] + "\n... [TRUNCATED]"


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Dispatch one MCP tool call deterministically."""
    if name == "zpd_frontier_mutate":
        raw_tasks = arguments.get("tasks") or []
        tasks = [
            TaskCandidate(
                task_id=str(t["task_id"]),
                difficulty=float(t.get("difficulty", 0.5)),
                pass_rate=float(t["pass_rate"]),
                attempts=int(t.get("attempts", 0)),
            )
            for t in raw_tasks
        ]
        low = float(arguments.get("low", 0.35))
        high = float(arguments.get("high", 0.65))
        step = float(arguments.get("step", 0.1))
        top_k = int(arguments["top_k"]) if arguments.get("top_k") is not None else None
        res = select_frontier(tasks, low=low, high=high, step=step, top_k=top_k)
        return {"count": len(res), "mutations": [m.to_dict() for m in res]}

    if name == "zpd_elites_insert":
        raw_dims = arguments.get("dimensions") or [
            {"name": "d0", "min_val": 0.0, "max_val": 1.0, "bins": 10}
        ]
        dims = [
            BehaviorDimension(
                name=str(d["name"]),
                min_val=float(d["min_val"]),
                max_val=float(d["max_val"]),
                bins=int(d["bins"]),
            )
            for d in raw_dims
        ]
        grid = ElitesGrid(dims)
        inserted = 0
        for item in arguments.get("items") or []:
            ok, _ = grid.insert(
                item_id=str(item["item_id"]),
                fitness=float(item["fitness"]),
                features=[float(x) for x in item["features"]],
            )
            if ok:
                inserted += 1
        out = grid.to_dict()
        out["inserted_count"] = inserted
        return out

    if name == "zpd_model_check":
        initial = [str(s) for s in (arguments.get("initial_states") or [])]
        transitions = {
            str(k): [str(v) for v in vs] for k, vs in (arguments.get("transitions") or {}).items()
        }
        forbidden = {str(s) for s in (arguments.get("forbidden_states") or [])}
        max_depth = int(arguments.get("max_depth", 64))
        max_states = int(arguments.get("max_states", 10_000))
        check_deadlock = bool(arguments.get("check_deadlock", True))
        check_res = check_invariants(
            initial,
            transitions,
            lambda s: s not in forbidden,
            max_depth=max_depth,
            max_states=max_states,
            check_deadlock=check_deadlock,
        )
        return check_res.to_dict()

    if name == "zpd_allocate_budget":
        arms = [
            ArmState(
                arm_id=str(a["arm_id"]),
                alpha=float(a.get("alpha", 1.0)),
                beta=float(a.get("beta", 1.0)),
                spent=float(a.get("spent", 0.0)),
                consecutive_failures=int(a.get("consecutive_failures", 0)),
                halted=bool(a.get("halted", False)),
                halt_reason=str(a.get("halt_reason", "")),
            )
            for a in (arguments.get("arms") or [])
        ]
        alloc = GittinsAllocator(arms, c=float(arguments.get("c", 1.4)))
        budget = float(arguments.get("total_budget", 10.0))
        step_cost = float(arguments.get("step_cost", 1.0))
        decisions = alloc.allocate(budget, step_cost=step_cost)
        return {"total_budget": budget, "decisions": [d.to_dict() for d in decisions]}

    if name == "zpd_lineage":
        return {"version": __version__, "lineage": BWI_LINEAGE}

    if name == "zpd_doctor":
        bin_path = find_worker_binary()
        ping = worker_ping()
        return {
            "version": __version__,
            "python_version": sys.version.split()[0],
            "rust_worker_found": bin_path is not None,
            "rust_worker_healthy": bool(ping and ping.get("ok")),
            "fallback_available": True,
        }

    raise ValueError(f"Unknown tool: {name!r}")


def handle_jsonrpc_request(req: dict[str, Any]) -> dict[str, Any]:
    """Handle a single JSON-RPC 2.0 MCP request."""
    req_id = req.get("id")
    method = str(req.get("method", ""))
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "zpd-forge", "version": __version__},
                "capabilities": {"tools": {}},
            },
        }
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": t["name"],
                        "description": t["description"],
                        "inputSchema": {"type": "object", "properties": {}},
                    }
                    for t in MCP_TOOLS
                ]
            },
        }
    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        try:
            res = call_tool(tool_name, args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": _bound_output(res)}]},
            }
        except (ValueError, KeyError, TypeError, OSError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_self_test() -> dict[str, Any]:
    """Run deterministic JSON-RPC 2.0 self-test across all 6 MCP tools."""
    init_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    list_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tools = list_resp["result"]["tools"]

    samples: list[tuple[str, dict[str, Any]]] = [
        (
            "zpd_frontier_mutate",
            {"tasks": [{"task_id": "t1", "difficulty": 0.5, "pass_rate": 0.5}]},
        ),
        (
            "zpd_elites_insert",
            {
                "dimensions": [{"name": "x", "min_val": 0.0, "max_val": 1.0, "bins": 5}],
                "items": [{"item_id": "e1", "fitness": 0.9, "features": [0.4]}],
            },
        ),
        (
            "zpd_model_check",
            {
                "initial_states": ["s0"],
                "transitions": {"s0": ["s1"], "s1": ["s0"]},
                "forbidden_states": ["bad"],
            },
        ),
        (
            "zpd_allocate_budget",
            {
                "arms": [{"arm_id": "a1", "alpha": 4.0, "beta": 2.0}],
                "total_budget": 4.0,
            },
        ),
        ("zpd_lineage", {}),
        ("zpd_doctor", {}),
    ]

    results: dict[str, bool] = {}
    for idx, (tool_name, args) in enumerate(samples, start=3):
        resp = handle_jsonrpc_request(
            {
                "jsonrpc": "2.0",
                "id": idx,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": args},
            }
        )
        results[tool_name] = "result" in resp and "content" in resp["result"]

    ok = (
        init_resp["result"]["serverInfo"]["name"] == "zpd-forge"
        and len(tools) == len(MCP_TOOLS)
        and all(results.values())
    )
    return {"ok": ok, "tools_tested": len(results), "results": results}


def main(argv: Sequence[str] | None = None) -> int:
    """Run Stdio JSON-RPC 2.0 MCP server loop or --self-test."""
    parser = argparse.ArgumentParser(
        prog="zpd-forge-mcp", description="Stdio MCP server for zpd-forge."
    )
    parser.add_argument("--self-test", action="store_true", help="Run deterministic MCP self-test.")
    args = parser.parse_args(argv)

    if args.self_test:
        report = run_self_test()
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        return 0 if report["ok"] else 1

    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        try:
            req = json.loads(text)
            resp = handle_jsonrpc_request(req)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
