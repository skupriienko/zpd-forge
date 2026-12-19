"""Command-line interface for zpd-forge."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import BWI_LINEAGE, __version__
from .allocator import ArmState, GittinsAllocator
from .frontier import TaskCandidate, select_frontier
from .map_elites import BehaviorDimension, ElitesGrid
from .model_check import check_invariants
from .rust_core import find_worker_binary, worker_ping


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return
    for k, v in payload.items():
        sys.stdout.write(f"{k}: {v}\n")


def _load_json_input(path_str: str) -> dict[str, Any]:
    raw = Path(path_str).read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise TypeError("Input JSON must be an object")
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zpd-forge",
        description="Open-ended ZPD curriculum generator, MAP-Elites explorer, invariant checker, and R&D allocator.",
    )
    parser.add_argument("--json", action="store_true", dest="json_output", help="Emit JSON output.")
    sub = parser.add_subparsers(dest="command", required=True)

    lin_p = sub.add_parser("lineage", help="Show BWI-328..331 -> PROTO-V49-05 lineage.")
    lin_p.add_argument("--json", action="store_true", dest="sub_json", help="Emit JSON output.")

    doc_p = sub.add_parser(
        "doctor", help="Check runtime, Pure Safe Rust worker, and fallback parity."
    )
    doc_p.add_argument("--json", action="store_true", dest="sub_json", help="Emit JSON output.")

    fr_p = sub.add_parser("frontier", help="BWI-328: Mutate & rank tasks by ZPD binary entropy.")
    fr_p.add_argument(
        "--pass-rate", type=float, default=0.5, help="Single task pass rate in [0, 1]."
    )
    fr_p.add_argument("--difficulty", type=float, default=0.5, help="Current task difficulty.")
    fr_p.add_argument("--input", default="", help="Optional JSON file with {'tasks': [...]}.")
    fr_p.add_argument("--json", action="store_true", dest="sub_json", help="Emit JSON output.")

    el_p = sub.add_parser("elites", help="BWI-329: Insert candidates into N-D MAP-Elites grid.")
    el_p.add_argument(
        "--bins", type=int, default=10, help="Bins per dimension for default 2D grid."
    )
    el_p.add_argument("--input", default="", help="Optional JSON file with dimensions & items.")
    el_p.add_argument("--json", action="store_true", dest="sub_json", help="Emit JSON output.")

    ck_p = sub.add_parser("check", help="BWI-330: Bounded Kripke BFS safety & deadlock check.")
    ck_p.add_argument("--input", default="", help="Optional JSON file with Kripke model.")
    ck_p.add_argument("--max-depth", type=int, default=64, help="BFS depth bound.")
    ck_p.add_argument("--json", action="store_true", dest="sub_json", help="Emit JSON output.")

    al_p = sub.add_parser("allocate", help="BWI-331: Gittins/Bayesian-UCB R&D budget allocator.")
    al_p.add_argument(
        "--budget", type=float, default=10.0, help="Total compute budget to allocate."
    )
    al_p.add_argument("--input", default="", help="Optional JSON file with {'arms': [...]}.")
    al_p.add_argument("--json", action="store_true", dest="sub_json", help="Emit JSON output.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    as_json = bool(getattr(args, "json_output", False) or getattr(args, "sub_json", False))

    if args.command == "lineage":
        _emit({"version": __version__, "lineage": BWI_LINEAGE}, as_json=as_json)
        return 0

    if args.command == "doctor":
        bin_path = find_worker_binary()
        ping = worker_ping()
        _emit(
            {
                "version": __version__,
                "python_version": sys.version.split()[0],
                "rust_worker_found": bin_path is not None,
                "rust_worker_healthy": bool(ping and ping.get("ok")),
                "fallback_available": True,
            },
            as_json=as_json,
        )
        return 0

    if args.command == "frontier":
        if args.input:
            data = _load_json_input(args.input)
            tasks = [
                TaskCandidate(
                    task_id=str(t["task_id"]),
                    difficulty=float(t.get("difficulty", 0.5)),
                    pass_rate=float(t["pass_rate"]),
                )
                for t in data.get("tasks", [])
            ]
        else:
            tasks = [
                TaskCandidate(
                    task_id="task-0", difficulty=args.difficulty, pass_rate=args.pass_rate
                )
            ]
        res = select_frontier(tasks)
        _emit({"count": len(res), "mutations": [m.to_dict() for m in res]}, as_json=as_json)
        return 0

    if args.command == "elites":
        if args.input:
            data = _load_json_input(args.input)
            dims = [
                BehaviorDimension(
                    name=str(d["name"]),
                    min_val=float(d["min_val"]),
                    max_val=float(d["max_val"]),
                    bins=int(d["bins"]),
                )
                for d in data["dimensions"]
            ]
            items = data.get("items", [])
        else:
            dims = [
                BehaviorDimension("complexity", 0.0, 1.0, int(args.bins)),
                BehaviorDimension("novelty", 0.0, 1.0, int(args.bins)),
            ]
            items = [
                {"item_id": "seed-a", "fitness": 0.72, "features": [0.25, 0.40]},
                {"item_id": "seed-b", "fitness": 0.85, "features": [0.25, 0.40]},
                {"item_id": "seed-c", "fitness": 0.64, "features": [0.80, 0.75]},
            ]
        grid = ElitesGrid(dims)
        for item in items:
            grid.insert(
                str(item["item_id"]), float(item["fitness"]), [float(x) for x in item["features"]]
            )
        _emit(grid.to_dict(), as_json=as_json)
        return 0

    if args.command == "check":
        if args.input:
            data = _load_json_input(args.input)
            initial = [str(s) for s in data.get("initial_states", [])]
            transitions = {
                str(k): [str(v) for v in vs] for k, vs in data.get("transitions", {}).items()
            }
            forbidden = {str(s) for s in data.get("forbidden_states", [])}
        else:
            initial = ["init"]
            transitions = {"init": ["ready"], "ready": ["done"], "done": ["ready"]}
            forbidden = {"panic"}
        check_res = check_invariants(
            initial,
            transitions,
            lambda s: s not in forbidden,
            max_depth=int(args.max_depth),
        )
        _emit(check_res.to_dict(), as_json=as_json)
        return 0 if check_res.status == "SAFE" else 1

    if args.command == "allocate":
        if args.input:
            data = _load_json_input(args.input)
            arms = [
                ArmState(
                    arm_id=str(a["arm_id"]),
                    alpha=float(a.get("alpha", 1.0)),
                    beta=float(a.get("beta", 1.0)),
                    spent=float(a.get("spent", 0.0)),
                    consecutive_failures=int(a.get("consecutive_failures", 0)),
                    halted=bool(a.get("halted", False)),
                )
                for a in data.get("arms", [])
            ]
        else:
            arms = [
                ArmState("hypothesis-alpha", alpha=5.0, beta=2.0),
                ArmState("hypothesis-beta", alpha=2.0, beta=4.0),
                ArmState(
                    "hypothesis-gamma",
                    alpha=1.0,
                    beta=6.0,
                    consecutive_failures=5,
                    halted=True,
                    halt_reason="consecutive_failures>=5",
                ),
            ]
        alloc = GittinsAllocator(arms)
        decisions = alloc.allocate(float(args.budget))
        _emit(
            {"total_budget": float(args.budget), "decisions": [d.to_dict() for d in decisions]},
            as_json=as_json,
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
