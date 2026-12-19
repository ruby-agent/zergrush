"""Cluster ranking.

Default rank = cluster size x source diversity, where
source diversity = distinct angles x distinct families among the members.

The critic score is carried along as a secondary column. It is never used to
filter or to order clusters: score filters push the pool toward the obvious
and drop the surprising ideas that a swarm is for. Ties are broken by size and
then by first appearance in the pool, not by score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Any


@dataclass
class Idea:
    id: str
    stage: str
    worker_id: str
    model: str
    family: str
    angle: str
    text: str
    angles: list[str] = field(default_factory=list)  # angles this idea draws on
    sources: list[str] = field(default_factory=list)  # for cross ideas: pool ids it combines

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Idea":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class RankedCluster:
    id: str
    title: str
    members: list[str]
    size: int
    angles: list[str]
    families: list[str]
    models: list[str]
    diversity: int
    rank_score: int
    critic_mean: float | None
    critic_n: int

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def rank_clusters(
    groups: list[dict[str, Any]],
    pool: list[Idea],
    scores: dict[str, list[dict[str, Any]]] | None = None,
) -> list[RankedCluster]:
    """Rank ``groups`` (``[{"title", "members"}]``) and renumber them C1.. by rank."""
    scores = scores or {}
    by_id = {i.id: i for i in pool}
    order = {i.id: n for n, i in enumerate(pool)}
    ranked = []
    for g in groups:
        members = [m for m in g["members"] if m in by_id]
        if not members:
            continue
        ideas = [by_id[m] for m in members]
        angles = sorted({a for i in ideas for a in (i.angles or [i.angle]) if a})
        families = sorted({i.family for i in ideas})
        models = sorted({i.model for i in ideas})
        diversity = max(1, len(angles)) * max(1, len(families))
        vals = [s["score"] for m in members for s in scores.get(m, [])]
        ranked.append(
            RankedCluster(
                id="",
                title=g.get("title") or ideas[0].text[:60],
                members=members,
                size=len(members),
                angles=angles,
                families=families,
                models=models,
                diversity=diversity,
                rank_score=len(members) * diversity,
                critic_mean=round(mean(vals), 2) if vals else None,
                critic_n=len(vals),
            )
        )
    ranked.sort(key=lambda c: (-c.rank_score, -c.size, min(order[m] for m in c.members)))
    for n, c in enumerate(ranked, 1):
        c.id = f"C{n}"
    return ranked


def normalize_groups(groups: list[dict[str, Any]], pool: list[Idea]) -> list[dict[str, Any]]:
    """Make the clustering a partition of the pool.

    Unknown ids are dropped, an id claimed twice stays in its first cluster,
    and ideas the clusterer left out become singleton clusters.
    """
    known = {i.id for i in pool}
    seen: set[str] = set()
    out = []
    for g in groups:
        members = []
        for m in g.get("members", []):
            if m in known and m not in seen:
                seen.add(m)
                members.append(m)
        if members:
            out.append({"title": g.get("title", ""), "members": members})
    for i in pool:
        if i.id not in seen:
            out.append({"title": i.text[:60], "members": [i.id]})
    return out
