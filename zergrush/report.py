"""Markdown report for a finished run directory."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _cell(value: Any) -> str:
    s = str(value).replace("|", "\\|").replace("\n", " ")
    return s


def _short(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def build_report(run_dir: str | Path, top: int = 20) -> str:
    d = Path(run_dir)
    if not (d / "summary.json").exists():
        raise FileNotFoundError(f"{d} is not a zergrush run directory (no summary.json)")
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    clusters = json.loads((d / "clusters.json").read_text(encoding="utf-8"))
    pool = {i["id"]: i for i in _read_jsonl(d / "pool.jsonl")}
    calls = _read_jsonl(d / "calls.jsonl")
    final = (d / "final.md").read_text(encoding="utf-8") if (d / "final.md").exists() else ""

    out: list[str] = [f"# zergrush report: {summary['run_id']}", ""]
    stopped = " **Stopped by budget:** " + summary["budget_reason"] + "." if summary.get("stopped_by_budget") else ""
    out.append(
        f"{summary['ideas']} ideas, {summary['clusters']} clusters, {summary['calls']} calls, "
        f"${summary['cost_usd']:.4f}.{stopped}"
    )
    if summary.get("unpriced_models"):
        out.append(f"\nNo price set for: {', '.join(summary['unpriced_models'])} (cost counted as 0).")
    out.append("")

    out += [
        "## Clusters",
        "",
        "Ranked by size × source diversity (distinct angles × distinct families). "
        "The critic column is secondary and never filters.",
        "",
        "| # | cluster | size | angles | families | diversity | rank | critic | models | angles fed | members |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n, c in enumerate(clusters[:top], 1):
        critic = f"{c['critic_mean']:.1f} (n={c['critic_n']})" if c.get("critic_mean") is not None else "–"
        out.append(
            "| "
            + " | ".join(
                _cell(x)
                for x in (
                    n,
                    f"**{c['id']}** {_short(c['title'], 70)}",
                    c["size"],
                    len(c["angles"]),
                    len(c["families"]),
                    c["diversity"],
                    c["rank_score"],
                    critic,
                    ", ".join(c["models"]),
                    "; ".join(_short(a, 40) for a in c["angles"]),
                    " ".join(c["members"]),
                )
            )
            + " |"
        )
    if len(clusters) > top:
        out.append(f"\n…and {len(clusters) - top} more clusters (see clusters.json).")
    out.append("")

    # Who earns their place: contribution of each model and angle to the top clusters.
    top_members = {m for c in clusters[:top] for m in c["members"]}
    per_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"family": "", "calls": 0, "errors": 0, "tin": 0, "tout": 0, "cost": 0.0, "lat": []}
    )
    for r in calls:
        pm = per_model[r["model"]]
        pm["family"] = r["family"]
        if r.get("error", "").startswith("budget:"):
            continue
        pm["calls"] += 1
        pm["errors"] += 1 if r.get("error") else 0
        pm["tin"] += r.get("tokens_in", 0)
        pm["tout"] += r.get("tokens_out", 0)
        pm["cost"] += r.get("cost", 0.0)
        pm["lat"].append(r.get("latency", 0.0))
    ideas_by_model: dict[str, list[str]] = defaultdict(list)
    ideas_by_angle: dict[str, list[str]] = defaultdict(list)
    for i in pool.values():
        ideas_by_model[i["model"]].append(i["id"])
        for a in i.get("angles") or [i["angle"]]:
            ideas_by_angle[a].append(i["id"])

    out += [
        "## Models",
        "",
        f"| model | family | calls | errors | tokens in | tokens out | cost $ | mean latency s | ideas | in top {top} |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, pm in sorted(per_model.items()):
        ids = ideas_by_model.get(name, [])
        lat = f"{mean(pm['lat']):.2f}" if pm["lat"] else "–"
        out.append(
            f"| {_cell(name)} | {_cell(pm['family'])} | {pm['calls']} | {pm['errors']} | {pm['tin']} | "
            f"{pm['tout']} | {pm['cost']:.4f} | {lat} | {len(ids)} | {sum(1 for i in ids if i in top_members)} |"
        )
    out += ["", "## Angles", "", f"| angle | ideas | in top {top} |", "|---|---|---|"]
    for angle, ids in sorted(ideas_by_angle.items(), key=lambda kv: -len(kv[1])):
        out.append(f"| {_cell(_short(angle, 80))} | {len(ids)} | {sum(1 for i in ids if i in top_members)} |")
    out.append("")

    bt_path = d / "backtest.json"
    if bt_path.exists():
        out += backtest_section(json.loads(bt_path.read_text(encoding="utf-8")))
    elif summary.get("truth_path"):
        out += ["## Backtest", "", "_The match stage did not run (see Notes), so there is no backtest._", ""]

    if summary.get("stages_skipped"):
        out += ["## Notes", ""]
        for k, v in summary["stages_skipped"].items():
            out.append(f"- {k}: {v}")
        out.append("")

    out += ["## Final answer", "", final.strip() or "_No final answer (merge did not run)._", ""]
    return "\n".join(out)


def _pct(n: int, of: int) -> str:
    return f"{n}/{of} ({100 * n / of:.0f}%)" if of else "–"


def backtest_section(bt: dict[str, Any]) -> list[str]:
    judges = ", ".join(f"{j['model']} ({j['family']})" for j in bt.get("judges", []))
    out = [
        "## Backtest",
        "",
        f"Blind matcher judges: {judges or '–'}. Full means every judge said full; partial means at least one "
        "said full or partial. Who, where and at which stage are taken from the ideas at the target's best level.",
        "",
        "| target | found | full / partial ideas | models | families | angles | stage | cluster (rank) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in bt["targets"]:
        cluster = f"{t['cluster']} (#{t['cluster_rank']})" if t.get("cluster") else "–"
        out.append(
            "| "
            + " | ".join(
                _cell(x)
                for x in (
                    f"**{t['id']}** {_short(t['text'], 60)}",
                    t["found"],
                    f"{t['full_ideas']} / {t['partial_ideas']}",
                    ", ".join(t["models"]) or "–",
                    ", ".join(t["families"]) or "–",
                    "; ".join(_short(a, 40) for a in t["angles"]) or "–",
                    ", ".join(t["stages"]) or "–",
                    cluster,
                )
            )
            + " |"
        )
    out += ["", "| recall | full | partial |", "|---|---|---|"]
    for key, r in bt["recall"].items():
        label = "whole pool" if key == "all" else f"top {key[3:]} clusters"
        out.append(f"| {label} | {_pct(r['full'], r['of'])} | {_pct(r['partial'], r['of'])} |")
    out += ["", "Targets nobody found:", ""]
    by_id = {t["id"]: t for t in bt["targets"]}
    out += [f"- **{i}** {_short(by_id[i]['text'], 100)}" for i in bt["not_found"]] or ["- none"]
    a = bt["agreement"]
    out.append("")
    if a.get("rate") is not None:
        line = f"Judge agreement: {100 * a['rate']:.0f}% of {a['pairs']} idea × target pairs"
        if a.get("rate_with_match") is not None:
            line += (f", {100 * a['rate_with_match']:.0f}% of the {a['pairs_with_match']} pairs "
                     "where some judge saw a match")
        out.append(line + f"; {len(bt.get('disagreements', []))} disagreements in backtest.json.")
    else:
        out.append("Judge agreement: – (no idea was seen by two judges).")
    b = bt.get("batches") or {}
    if b.get("failed"):
        out.append(f"\n{b['failed']} of {b['failed'] + b['ok']} matcher batches failed.")
    out.append("")
    return out
