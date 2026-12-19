"""Command line: ``zergrush run``, ``zergrush report`` and ``zergrush mcp``."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from zergrush import mcp
from zergrush.config import RecipeError, load_recipe
from zergrush.report import build_report
from zergrush.run import run_recipe


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        recipe = load_recipe(args.recipe, truth=args.truth)
    except (OSError, RecipeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.dry_run:
        for m in recipe.models:
            m.api = "fake"
            m.key_env = ""
    if args.max_usd is not None:
        recipe.budget.max_usd = args.max_usd
    if args.max_calls is not None:
        recipe.budget.max_calls = args.max_calls
    run_dir = asyncio.run(run_recipe(recipe, args.out, recipe_path=args.recipe))
    report = build_report(run_dir)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    print(
        f"{run_dir}\n  ideas={summary['ideas']} clusters={summary['clusters']} "
        f"calls={summary['calls']} cost=${summary['cost_usd']:.4f}"
        + (f"  STOPPED: {summary['budget_reason']}" if summary["stopped_by_budget"] else "")
    )
    bt = summary.get("backtest")
    if bt:
        print(
            f"  backtest: recall full={bt['found_full']}/{bt['targets']} partial={bt['found_partial']}/{bt['targets']}"
            f"  never found={bt['not_found']}"
        )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    try:
        text = build_report(args.run_dir, top=args.top)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.write:
        Path(args.run_dir, "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="zergrush", description="A swarm of light LLM calls across model families.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a recipe")
    r.add_argument("recipe", help="recipe YAML file")
    r.add_argument("--out", default="runs", help="directory for run folders (default: runs)")
    r.add_argument("--dry-run", action="store_true", help="use the offline fake provider for every model")
    r.add_argument("--max-usd", type=float, help="override budget.max_usd")
    r.add_argument("--max-calls", type=int, help="override budget.max_calls")
    r.add_argument("--truth", help="truth YAML (targets) for a backtest; overrides the recipe's truth key")
    r.set_defaults(func=_cmd_run)

    rep = sub.add_parser("report", help="print a markdown report for a run directory")
    rep.add_argument("run_dir")
    rep.add_argument("--top", type=int, default=20, help="clusters to show (default 20)")
    rep.add_argument("--write", action="store_true", help="also write report.md into the run directory")
    rep.set_defaults(func=_cmd_report)

    m = sub.add_parser("mcp", help="serve the swarm as MCP tools over stdio")
    mcp.add_arguments(m)
    m.set_defaults(func=mcp.serve_args)

    args = p.parse_args(argv)
    return args.func(args)
