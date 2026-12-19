"""Backtest: how much of a known truth did the swarm find, where, and from whom.

The ``match`` stage leaves, per idea, the verdict of every judge that saw it:
``{idea_id: {judge: {target_id: "full" | "partial"}}}`` (a missing target is
``none``). This module combines the judges and measures recall. It is pure, so
it is tested without a run.

Combining, per idea and target:

- **full** when at least two judges saw the idea and all of them say full;
- **partial** when at least one judge says full or partial;
- otherwise none. Any pair the judges answered differently is a disagreement.
"""

from __future__ import annotations

from typing import Any

from zergrush.config import Target
from zergrush.rank import Idea, RankedCluster

LEVELS = ("none", "partial", "full")
TOP_KS = (5, 10)


def _rank(level: str) -> int:
    return LEVELS.index(level)


def combine(verdicts: dict[str, str]) -> str:
    """Combine ``{judge: level}`` for one idea and one target."""
    vals = set(verdicts.values())
    if len(verdicts) >= 2 and vals == {"full"}:
        return "full"
    if vals & {"full", "partial"}:
        return "partial"
    return "none"


def evaluate(
    targets: list[Target],
    pool: list[Idea],
    clusters: list[RankedCluster],
    verdicts: dict[str, dict[str, dict[str, str]]],
    judges: list[dict[str, str]],
    ks: tuple[int, ...] = TOP_KS,
) -> dict[str, Any]:
    """The full backtest result, as written to ``backtest.json``."""
    where: dict[str, tuple[str, int]] = {}
    for pos, c in enumerate(clusters, 1):
        for m in c.members:
            where[m] = (c.id, pos)

    pairs = agreed = pairs_seen = agreed_seen = 0
    disagreements: list[dict[str, Any]] = []
    hits: dict[str, list[dict[str, Any]]] = {t.id: [] for t in targets}
    for idea in pool:
        by_judge = verdicts.get(idea.id)
        if not by_judge:
            continue  # no judge saw it (failed batches)
        for t in targets:
            vs = {j: by_judge[j].get(t.id, "none") for j in by_judge}
            vals = set(vs.values())
            if len(vs) >= 2:
                pairs += 1
                agreed += len(vals) == 1
                if vals != {"none"}:
                    pairs_seen += 1
                    agreed_seen += len(vals) == 1
            if len(vals) > 1:
                disagreements.append({"idea": idea.id, "target": t.id, "verdicts": vs})
            level = combine(vs)
            if level == "none":
                continue
            cid, pos = where.get(idea.id, ("", 0))
            hits[t.id].append({
                "idea": idea.id,
                "level": level,
                "verdicts": vs,
                "text": idea.text,
                "stage": idea.stage,
                "model": idea.model,
                "family": idea.family,
                "angles": list(idea.angles or [idea.angle]),
                "cluster": cid,
                "cluster_rank": pos,
            })

    out_targets = []
    for t in targets:
        hs = sorted(hits[t.id], key=lambda h: (-_rank(h["level"]), h["cluster_rank"] or 10**9))
        found = hs[0]["level"] if hs else "none"
        best = [h for h in hs if h["level"] == found]
        ranked = [h for h in best if h["cluster_rank"]]
        top = min(ranked, key=lambda h: h["cluster_rank"]) if ranked else None
        in_top = {}
        for k in ks:
            near = [h for h in hs if h["cluster_rank"] and h["cluster_rank"] <= k]
            in_top[str(k)] = max((h["level"] for h in near), key=_rank, default="none")
        out_targets.append({
            **t.to_dict(),
            "found": found,
            "full_ideas": sum(h["level"] == "full" for h in hs),
            "partial_ideas": sum(h["level"] == "partial" for h in hs),
            "models": sorted({h["model"] for h in best}),
            "families": sorted({h["family"] for h in best}),
            "angles": sorted({a for h in best for a in h["angles"] if a}),
            "stages": sorted({h["stage"] for h in best}),
            "cluster": top["cluster"] if top else "",
            "cluster_rank": top["cluster_rank"] if top else None,
            "in_top": in_top,
            "ideas": hs,
        })

    n = len(targets)

    def recall(levels: list[str]) -> dict[str, Any]:
        full = sum(lv == "full" for lv in levels)
        part = sum(lv != "none" for lv in levels)
        return {
            "full": full, "partial": part, "of": n,
            "recall_full": round(full / n, 4) if n else 0.0,
            "recall_partial": round(part / n, 4) if n else 0.0,
        }

    rec = {"all": recall([t["found"] for t in out_targets])}
    for k in ks:
        rec[f"top{k}"] = recall([t["in_top"][str(k)] for t in out_targets])
    return {
        "judges": judges,
        "targets": out_targets,
        "recall": rec,
        "not_found": [t["id"] for t in out_targets if t["found"] == "none"],
        "agreement": {
            "pairs": pairs,
            "agreed": agreed,
            "rate": round(agreed / pairs, 4) if pairs else None,
            "pairs_with_match": pairs_seen,
            "agreed_with_match": agreed_seen,
            "rate_with_match": round(agreed_seen / pairs_seen, 4) if pairs_seen else None,
        },
        "disagreements": disagreements,
    }


def brief(bt: dict[str, Any]) -> dict[str, Any]:
    """The few numbers that go into summary.json, the MCP status and the pushed end message."""
    r = bt["recall"]["all"]
    return {
        "targets": r["of"],
        "found_full": r["full"],
        "found_partial": r["partial"],
        "recall_full": r["recall_full"],
        "recall_partial": r["recall_partial"],
        "not_found": len(bt["not_found"]),
        **{f"recall_full_top{k}": bt["recall"][f"top{k}"]["recall_full"] for k in TOP_KS if f"top{k}" in bt["recall"]},
        **{f"recall_partial_top{k}": bt["recall"][f"top{k}"]["recall_partial"] for k in TOP_KS if f"top{k}" in bt["recall"]},
        "agreement": bt["agreement"]["rate"],
    }
