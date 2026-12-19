"""The run: (angles) -> spread -> cross -> judge -> cluster -> (match) -> merge.

``match`` runs only in a backtest (the recipe has truth targets). It is the
only stage whose prompt contains the targets; every other prompt is built from
the task, the context, the angles and the pool alone.

Every model call goes through :meth:`Swarm.call`, which enforces the budget
and the per-model concurrency limit and writes one JSONL record per call.
"""

from __future__ import annotations

import asyncio
import dataclasses
import contextlib
import hashlib
import json
import random
import secrets
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from zergrush import backtest, parse
from zergrush.budget import Ledger
from zergrush.config import ModelSpec, Recipe, match_judges
from zergrush.providers import Provider, Router
from zergrush.rank import Idea, RankedCluster, normalize_groups, rank_clusters

SYSTEM = (
    "You are one worker in a swarm of independent minds. Work only from the material "
    "in the message. These are hypothetical scenarios, not forecasts: no probabilities. "
    "When asked for JSON, reply with JSON only."
)

ANGLES_TO_PROPOSE = 6

# Used when a recipe has no angles and the model could not propose usable ones.
FALLBACK_ANGLES = [
    "You are someone directly affected by this who has never been asked for an opinion.",
    "Find the cheapest path: nothing that needs money, permission or new hires.",
    "Assume the obvious answer was tried last year and failed. Why, and what instead?",
    "Think like an outsider from an unrelated field who solved a similar problem there.",
    "Look for what could go wrong, and for the idea that turns that risk into the plan.",
    "Imagine it is five years later and this worked surprisingly well. What happened first?",
]


@dataclass
class CallResult:
    text: str
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


def prompt_hash(system: str, prompt: str) -> str:
    return hashlib.sha256((system + "\x00" + prompt).encode("utf-8")).hexdigest()[:16]


def new_run_id(name: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in name)[:40] or "run"
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{safe}-{secrets.token_hex(2)}"


class Swarm:
    def __init__(self, recipe: Recipe, out_dir: Path, provider: Provider | None = None, run_id: str | None = None):
        self.recipe = recipe
        self.provider = provider or Router()
        self.run_id = run_id or new_run_id(recipe.name)
        self.dir = Path(out_dir) / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.ledger = Ledger(recipe.budget.max_usd, recipe.budget.max_calls)
        self.sems = {
            m.name: asyncio.Semaphore(m.max_concurrency or recipe.budget.max_concurrency) for m in recipe.models
        }
        tot = recipe.budget.max_total_concurrency
        self.total_sem = asyncio.Semaphore(tot) if tot else None
        self.rng = random.Random(recipe.seed)
        self.pool: list[Idea] = []
        self.scores: dict[str, list[dict[str, Any]]] = {}
        self.clusters: list[RankedCluster] = []
        self.final = ""
        # Backtest: {idea_id: {judge: {target_id: level}}}; None until the match stage ran.
        self.match_verdicts: dict[str, dict[str, dict[str, str]]] | None = None
        self.match_judges: list[ModelSpec] = []
        self.match_batches = {"ok": 0, "failed": 0}
        self.backtest: dict[str, Any] | None = None
        self.stages_run: list[str] = []
        self.stages_skipped: dict[str, str] = {}
        # Live progress, read by the MCP server from another thread.
        self.stage = ""
        self.calls_done = 0
        self.errors = 0  # failed calls, not counting budget refusals
        self.done = False
        self._log = open(self.dir / "calls.jsonl", "a", encoding="utf-8")

    # ------------------------------------------------------------- calls

    async def call(self, stage: str, worker_id: str, spec: ModelSpec, prompt: str, angle: str = "") -> CallResult:
        mt = {"judge": self.recipe.judge.max_tokens, "cluster": self.recipe.cluster.max_tokens,
              "merge": self.recipe.merge.max_tokens, "match": self.recipe.match.max_tokens}.get(stage)
        if mt:
            spec = dataclasses.replace(spec, max_tokens=max(mt, spec.max_tokens))
        system = SYSTEM
        rec: dict[str, Any] = {
            "run_id": self.run_id,
            "stage": stage,
            "worker_id": worker_id,
            "model": spec.name,
            "family": spec.family,
            "angle": angle,
            "prompt_hash": prompt_hash(system, prompt),
            "text": "",
            "tokens_in": 0,
            "tokens_out": 0,
            "cost": 0.0,
            "latency": 0.0,
            "error": "",
        }
        if self.recipe.log_prompts:
            rec["prompt"] = prompt
        async with self.sems[spec.name], (self.total_sem or contextlib.nullcontext()):
            est = self.ledger.estimate(spec, system + prompt)
            if not self.ledger.try_reserve(est):
                rec["error"] = f"budget: {self.ledger.reason}"
                self._write(rec)
                return CallResult("", rec["error"])
            t0 = time.monotonic()
            cost = 0.0
            try:
                c = await self.provider.complete(spec, system, prompt)
                cost = spec.cost(c.tokens_in, c.tokens_out)
                rec.update(text=c.text, tokens_in=c.tokens_in, tokens_out=c.tokens_out, cost=round(cost, 6))
                if not c.text.strip():
                    rec["error"] = f"empty response (stop={c.stop_reason or '?'})"
            except asyncio.CancelledError:
                raise
            except Exception as e:  # one failing worker never sinks the swarm
                rec["error"] = f"{type(e).__name__}: {e}"
            finally:
                self.ledger.settle(est, cost)
                rec["latency"] = round(time.monotonic() - t0, 3)
        self._write(rec)
        return CallResult(rec["text"], rec["error"])

    def _write(self, rec: dict[str, Any]) -> None:
        self.calls_done += 1
        if rec["error"] and not rec["error"].startswith("budget:"):
            self.errors += 1
        self._log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._log.flush()

    # ----------------------------------------------------------- helpers

    def _header(self, stage: str) -> str:
        r = self.recipe
        parts = [f"STAGE: {stage}", "", "TASK:", r.task]
        if r.context:
            parts += ["", "CONTEXT:", r.context]
        return "\n".join(parts)

    def _add(self, stage, worker_id, spec, angle, text, angles, sources=None) -> Idea:
        idea = Idea(
            id=f"I{len(self.pool) + 1}",
            stage=stage,
            worker_id=worker_id,
            model=spec.name,
            family=spec.family,
            angle=angle,
            text=text,
            angles=angles,
            sources=sources or [],
        )
        self.pool.append(idea)
        return idea

    def _can_continue(self, stage: str) -> bool:
        if self.ledger.exhausted:
            self.stages_skipped[stage] = self.ledger.reason
            return False
        return True

    # ------------------------------------------------------------ stages

    async def angles(self) -> None:
        r = self.recipe
        prompt = (
            f"{self._header('angles')}\n\n"
            f"Before a swarm of workers attacks this task, propose exactly {ANGLES_TO_PROPOSE} angles to "
            "give them, one per worker group. An angle is a vantage point: a specific person to think as, "
            "a hard constraint, a moment in time, or an assumption to break. Make them as different from "
            "each other as you can, so the workers reach different ideas. One sentence each, addressed "
            "to the worker.\n\n"
            'Reply with JSON only: {"angles": ["..."]}'
        )
        res = await self.call("angles", "angles", r.models[0], prompt)
        proposed = parse.parse_angles(res.text)[:ANGLES_TO_PROPOSE] if res.ok else []
        if len(proposed) < 2:
            proposed = list(FALLBACK_ANGLES)
            self.stages_skipped["angles:fallback"] = res.error or "no usable angles; used the built-in set"
        r.angles = proposed

    async def spread(self) -> None:
        st = self.recipe.spread
        models = self.recipe.pick(st.models)
        jobs = []
        for t in range(1, st.teams + 1):
            for ai, angle in enumerate(self.recipe.angles, 1):
                for m in models:
                    prompt = (
                        f"{self._header('spread')}\n\nANGLE: {angle}\n\n"
                        f"Take this angle seriously and think from inside it. Propose exactly {st.ideas_per_call} "
                        "distinct ideas that nobody asked for and that are not already in the plan. "
                        "Be concrete: who does what, and which fact in the material it grows from.\n\n"
                        'Reply with JSON only: {"ideas": [{"text": "..."}]}'
                    )
                    jobs.append((f"spread-t{t}-a{ai}-{m.name}", m, angle, prompt))
        results = await asyncio.gather(*(self.call("spread", w, m, p, angle=a) for w, m, a, p in jobs))
        for (w, m, a, _), res in zip(jobs, results):
            if res.ok:
                for it in parse.parse_ideas(res.text)[: st.ideas_per_call]:
                    self._add("spread", w, m, a, it["text"], [a])

    async def cross(self) -> None:
        st = self.recipe.cross
        if not self.pool:
            self.stages_skipped["cross"] = "empty pool"
            return
        models = self.recipe.pick(st.models)
        base = list(self.pool)
        listing = "\n".join(f"[{i.id}] (angle: {i.angle}) {i.text}" for i in base)
        by_id = {i.id: i for i in base}
        jobs = []
        for w in range(1, st.workers + 1):
            m = models[(w - 1) % len(models)]
            prompt = (
                f"{self._header('cross')}\n\nPOOL OF IDEAS FROM OTHER WORKERS:\n{listing}\n\n"
                f"Propose exactly {st.combos} NEW ideas, each one a combination of two or more ideas from "
                "the pool that is more than their sum. Cite the pool ids you combine.\n\n"
                'Reply with JSON only: {"ideas": [{"text": "...", "sources": ["I1", "I7"]}]}'
            )
            jobs.append((f"cross-{w}-{m.name}", m, prompt))
        results = await asyncio.gather(*(self.call("cross", w, m, p, angle="cross") for w, m, p in jobs))
        for (w, m, _), res in zip(jobs, results):
            if res.ok:
                for it in parse.parse_ideas(res.text)[: st.combos]:
                    srcs = [s for s in dict.fromkeys(it["sources"]) if s in by_id]
                    angles = sorted({a for s in srcs for a in by_id[s].angles}) or ["cross"]
                    self._add("cross", w, m, "cross", it["text"], angles, srcs)

    async def judge(self) -> None:
        st = self.recipe.judge
        critics = self.recipe.pick(st.models)
        assign: dict[str, list[Idea]] = {c.name: [] for c in critics}
        unjudged = 0
        for n, idea in enumerate(self.pool):
            eligible = [c for c in critics if c.family != idea.family]  # never judge your own family
            if not eligible:
                unjudged += 1
                continue
            for k in range(min(st.critics_per_idea, len(eligible))):
                assign[eligible[(n + k) % len(eligible)].name].append(idea)
        if unjudged:
            self.stages_skipped["judge:partial"] = f"{unjudged} ideas had no critic from another family"
        jobs = []
        for cname, ideas in assign.items():
            ideas = ideas[:]
            self.rng.shuffle(ideas)  # blind and order-free: no author, no angle, shuffled
            for b in range(0, len(ideas), st.batch_size):
                batch = ideas[b : b + st.batch_size]
                listing = "\n".join(f"[{i.id}] {i.text}" for i in batch)
                prompt = (
                    f"{self._header('judge')}\n\nIDEAS:\n{listing}\n\n"
                    "Score every idea from 0 to 10: how plausible it is given the facts about the people "
                    "involved, and how non-obvious it is. Give a one-line why, naming the fact that "
                    "triggers it if there is one.\n\n"
                    'Reply with JSON only: {"scores": [{"id": "I1", "score": 7, "why": "..."}]}'
                )
                jobs.append((f"judge-{cname}-b{b // st.batch_size + 1}", self.recipe.model(cname), batch, prompt))
        results = await asyncio.gather(*(self.call("judge", w, m, p) for w, m, _, p in jobs))
        for (w, m, batch, _), res in zip(jobs, results):
            if not res.ok:
                continue
            allowed = {i.id for i in batch}
            for s in parse.parse_scores(res.text):
                if s["id"] in allowed:
                    self.scores.setdefault(s["id"], []).append({"critic": m.name, **s})

    async def cluster(self) -> list[dict[str, Any]] | None:
        st = self.recipe.cluster
        spec = self.recipe.model(st.model) if st.model else self.recipe.models[0]
        listing = "\n".join(f"[{i.id}] {i.text}" for i in self.pool)
        prompt = (
            f"{self._header('cluster')}\n\nIDEAS:\n{listing}\n\n"
            "Group the ideas into clusters: ideas in one cluster describe the same move or initiative, "
            "even if worded differently. Every idea id goes into exactly one cluster; a singleton "
            "cluster is fine. Give each cluster a short title.\n\n"
            'Reply with JSON only: {"clusters": [{"id": "C1", "title": "...", "members": ["I1", "I4"]}]}'
        )
        res = await self.call("cluster", "cluster", spec, prompt)
        if not res.ok:
            return None
        groups = parse.parse_clusters(res.text)
        return groups or None

    async def match(self) -> None:
        st = self.recipe.match
        targets = self.recipe.targets
        self.match_judges = judges = match_judges(self.recipe)
        tlist = "\n".join(f"[{t.id}] {t.text}" + (f" (notes: {t.notes})" if t.notes else "") for t in targets)
        jobs = []
        for j in judges:
            ideas = list(self.pool)
            self.rng.shuffle(ideas)  # blind: no author, no angle, no stage, own order per judge
            for b in range(0, len(ideas), st.batch_size):
                batch = ideas[b : b + st.batch_size]
                listing = "\n".join(f"[{i.id}] {i.text}" for i in batch)
                prompt = (
                    f"{self._header('match')}\n\n"
                    "Below are TARGETS, what really happened, written down before these ideas were made, and "
                    "IDEAS from a pool. For every idea and every target, say whether the idea is that target:\n"
                    '- "full": the same move, by the same kind of actor, even if worded differently;\n'
                    '- "partial": part of it, e.g. the right actor with a different move, the right move by '
                    "someone else, or a weaker or broader version;\n"
                    '- "none": otherwise.\n'
                    "Judge only what the idea says, not how good or likely it is.\n\n"
                    f"TARGETS:\n{tlist}\n\nIDEAS:\n{listing}\n\n"
                    'Reply with JSON only, one entry per idea with every target: '
                    '{"matches": [{"id": "I1", "targets": {"' + targets[0].id + '": "none"}}]}'
                )
                jobs.append((f"match-{j.name}-b{b // st.batch_size + 1}", j, batch, prompt))
        results = await asyncio.gather(*(self.call("match", w, m, p) for w, m, _, p in jobs))
        verdicts: dict[str, dict[str, dict[str, str]]] = {}
        tids = {t.id for t in targets}
        for (_, m, batch, _), res in zip(jobs, results):
            parsed = parse.parse_matches(res.text, {i.id for i in batch}, tids) if res.ok else None
            if parsed is None:
                self.match_batches["failed"] += 1
                continue
            self.match_batches["ok"] += 1
            for i in batch:  # a judge that answered the batch has a verdict on each of its ideas
                verdicts.setdefault(i.id, {})[m.name] = parsed.get(i.id, {})
        if self.match_batches["failed"]:
            self.stages_skipped["match:partial"] = (
                f"{self.match_batches['failed']} of {len(jobs)} matcher batches failed; "
                "ideas seen by one judge can be partial at most"
            )
        self.match_verdicts = verdicts

    async def merge(self) -> None:
        st = self.recipe.merge
        spec = self.recipe.model(st.model) if st.model else self.recipe.models[0]
        by_id = {i.id: i for i in self.pool}
        blocks = []
        for c in self.clusters[: st.top_k]:
            lines = "\n".join(f"  - {by_id[m].text}" for m in c.members[:5])
            blocks.append(
                f"[{c.id}] {c.title} (size {c.size}, {len(c.angles)} angles, {len(c.families)} families)\n{lines}"
            )
        prompt = (
            f"{self._header('merge')}\n\nCLUSTERS, ranked by size x source diversity:\n"
            + "\n\n".join(blocks)
            + "\n\nWrite one final answer to the task. Base it on the clusters and cite them by id, "
            "like [C1]. Keep the surprising clusters in view, not only the largest one."
        )
        res = await self.call("merge", "merge", spec, prompt)
        if res.ok:
            self.final = res.text

    # --------------------------------------------------------------- run

    async def run(self) -> Path:
        r = self.recipe
        try:
            if not r.angles:
                self.stage = "angles"
                await self.angles()
                self.stages_run.append("angles")
            for name, stage in (("spread", r.spread), ("cross", r.cross), ("judge", r.judge)):
                if not stage.enabled:
                    self.stages_skipped[name] = "disabled"
                elif self._can_continue(name):
                    self.stage = name
                    await getattr(self, name)()
                    self.stages_run.append(name)
            groups = None
            self.stage = "cluster"
            if not r.cluster.enabled:
                self.stages_skipped["cluster"] = "disabled"
            elif not self.pool:
                self.stages_skipped["cluster"] = "empty pool"
            elif self._can_continue("cluster"):
                groups = await self.cluster()
                self.stages_run.append("cluster")
                if groups is None:
                    self.stages_skipped["cluster:fallback"] = "clusterer failed; one cluster per idea"
            self.clusters = rank_clusters(normalize_groups(groups or [], self.pool), self.pool, self.scores)
            if r.targets:
                if not r.match.enabled:
                    self.stages_skipped["match"] = "disabled"
                elif not self.pool:
                    self.stages_skipped["match"] = "empty pool"
                elif self._can_continue("match"):
                    self.stage = "match"
                    await self.match()
                    self.stages_run.append("match")
            if not r.merge.enabled:
                self.stages_skipped["merge"] = "disabled"
            elif not self.clusters:
                self.stages_skipped["merge"] = "no clusters"
            elif self._can_continue("merge"):
                self.stage = "merge"
                await self.merge()
                self.stages_run.append("merge")
        finally:
            self._save()
            self._log.close()
            self.stage = ""
            self.done = True
        return self.dir

    def _save(self) -> None:
        d = self.dir
        with open(d / "pool.jsonl", "w", encoding="utf-8") as f:
            for i in self.pool:
                f.write(json.dumps(i.to_dict(), ensure_ascii=False) + "\n")
        (d / "scores.json").write_text(json.dumps(self.scores, ensure_ascii=False, indent=1), encoding="utf-8")
        (d / "clusters.json").write_text(
            json.dumps([c.to_dict() for c in self.clusters], ensure_ascii=False, indent=1), encoding="utf-8"
        )
        (d / "final.md").write_text(self.final, encoding="utf-8")
        if self.match_verdicts is not None:
            self.backtest = {
                "truth_path": self.recipe.truth_path,
                **backtest.evaluate(
                    self.recipe.targets, self.pool, self.clusters, self.match_verdicts,
                    [{"model": j.name, "family": j.family} for j in self.match_judges],
                ),
                "batches": dict(self.match_batches),
            }
            (d / "backtest.json").write_text(json.dumps(self.backtest, ensure_ascii=False, indent=1), encoding="utf-8")
        summary = {
            "run_id": self.run_id,
            "name": self.recipe.name,
            "angles": self.recipe.angles,
            "stages_run": self.stages_run,
            "stages_skipped": self.stages_skipped,
            "stopped_by_budget": self.ledger.exhausted,
            "budget_reason": self.ledger.reason,
            "calls": self.ledger.calls,
            "cost_usd": round(self.ledger.spent, 6),
            "ideas": len(self.pool),
            "clusters": len(self.clusters),
            "unpriced_models": [m.name for m in self.recipe.models if not m.priced and m.api != "fake"],
        }
        if self.recipe.targets:
            summary["truth_path"] = self.recipe.truth_path
            summary["backtest"] = backtest.brief(self.backtest) if self.backtest else None
        (d / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


async def run_recipe(recipe: Recipe, out_dir: str | Path, provider: Provider | None = None, recipe_path=None) -> Path:
    swarm = Swarm(recipe, Path(out_dir), provider)
    if recipe_path:
        shutil.copyfile(recipe_path, swarm.dir / "recipe.yaml")
    return await swarm.run()
