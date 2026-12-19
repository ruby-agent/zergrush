import asyncio
import json

from zergrush.config import parse_recipe
from zergrush.providers import Completion, FakeProvider, Router
from zergrush.run import run_recipe

FIELDS = {"run_id", "stage", "worker_id", "model", "family", "angle", "prompt_hash",
          "text", "tokens_in", "tokens_out", "cost", "latency", "error"}


def read_jsonl(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def run(recipe_dict, tmp_path, provider=None):
    recipe = parse_recipe(recipe_dict)
    return asyncio.run(run_recipe(recipe, tmp_path, provider))


def test_full_pipeline_with_fake(recipe_dict, tmp_path):
    d = run(recipe_dict, tmp_path)
    calls = read_jsonl(d / "calls.jsonl")
    assert all(FIELDS <= set(c) for c in calls)
    assert all(not c["error"] for c in calls)
    stages = [c["stage"] for c in calls]
    # spread = teams x angles x models = 1 x 3 x 3
    assert stages.count("spread") == 9
    assert stages.count("cross") == 2
    assert stages.count("cluster") == 1 and stages.count("merge") == 1
    assert len({c["run_id"] for c in calls}) == 1

    pool = read_jsonl(d / "pool.jsonl")
    assert len(pool) == 9 * 3 + 2 * 2
    assert [p["id"] for p in pool] == [f"I{n}" for n in range(1, len(pool) + 1)]
    cross = [p for p in pool if p["stage"] == "cross"]
    assert cross and all(p["sources"] for p in cross)

    clusters = json.loads((d / "clusters.json").read_text())
    assert sum(c["size"] for c in clusters) == len(pool)  # a partition: nothing dropped
    keys = [(c["rank_score"], c["size"]) for c in clusters]
    assert keys == sorted(keys, reverse=True)
    assert "[C1]" in (d / "final.md").read_text()

    summary = json.loads((d / "summary.json").read_text())
    assert summary["stages_run"] == ["spread", "cross", "judge", "cluster", "merge"]
    assert not summary["stopped_by_budget"]
    assert summary["cost_usd"] > 0


def test_judges_are_blind_and_never_score_their_own_family(recipe_dict, tmp_path):
    d = run(recipe_dict, tmp_path)
    pool = {p["id"]: p for p in read_jsonl(d / "pool.jsonl")}
    fam = {m["name"]: m["family"] for m in recipe_dict["models"]}
    scores = json.loads((d / "scores.json").read_text())
    assert scores
    for iid, entries in scores.items():
        assert len(entries) <= 2
        for e in entries:
            assert fam[e["critic"]] != pool[iid]["family"]
    for c in read_jsonl(d / "calls.jsonl"):
        if c["stage"] == "judge":
            for name in fam:  # no model names, families or angles leak into the judge prompt
                assert name not in c["prompt"]
            assert "angle-a" not in c["prompt"]


def test_single_family_gets_no_scores_but_keeps_ideas(recipe_dict, tmp_path):
    for m in recipe_dict["models"]:
        m["family"] = "same"
    d = run(recipe_dict, tmp_path)
    assert json.loads((d / "scores.json").read_text()) == {}
    clusters = json.loads((d / "clusters.json").read_text())
    assert sum(c["size"] for c in clusters) == len(read_jsonl(d / "pool.jsonl"))
    assert "judge:partial" in json.loads((d / "summary.json").read_text())["stages_skipped"]


def test_budget_stops_cleanly(recipe_dict, tmp_path):
    recipe_dict["budget"] = {"max_usd": 0.012}
    for m in recipe_dict["models"]:
        m["max_tokens"] = 1000  # each call reserves ~$0.005 of output
    d = run(recipe_dict, tmp_path)
    summary = json.loads((d / "summary.json").read_text())
    assert summary["stopped_by_budget"] and "max_usd" in summary["budget_reason"]
    assert summary["cost_usd"] <= 0.012
    calls = read_jsonl(d / "calls.jsonl")
    assert any(c["error"].startswith("budget:") for c in calls)
    assert "merge" not in summary["stages_run"]
    # partial results are still written and reportable
    assert (d / "clusters.json").exists() and (d / "pool.jsonl").exists()


def test_max_calls(recipe_dict, tmp_path):
    recipe_dict["budget"] = {"max_calls": 4}
    d = run(recipe_dict, tmp_path)
    calls = [c for c in read_jsonl(d / "calls.jsonl") if not c["error"]]
    assert len(calls) == 4
    assert json.loads((d / "summary.json").read_text())["stopped_by_budget"]


class Tracking(FakeProvider):
    def __init__(self):
        super().__init__(delay=0.01)
        self.inflight = {}
        self.peak = {}

    async def complete(self, spec, system, prompt):
        self.inflight[spec.name] = self.inflight.get(spec.name, 0) + 1
        self.peak[spec.name] = max(self.peak.get(spec.name, 0), self.inflight[spec.name])
        try:
            return await super().complete(spec, system, prompt)
        finally:
            self.inflight[spec.name] -= 1


def test_concurrency_per_model(recipe_dict, tmp_path):
    recipe_dict["budget"] = {"max_concurrency": 2}
    recipe_dict["models"][1]["max_concurrency"] = 1
    recipe_dict["stages"]["spread"]["teams"] = 3
    tracker = Tracking()
    run(recipe_dict, tmp_path, Router(fake=tracker))
    assert tracker.peak["m-claude"] == 2
    assert tracker.peak["m-gpt"] == 1


def test_failing_model_does_not_sink_the_run(recipe_dict, tmp_path):
    d = run(recipe_dict, tmp_path, Router(fake=FakeProvider(fail_models={"m-other"})))
    calls = read_jsonl(d / "calls.jsonl")
    failed = [c for c in calls if c["error"]]
    assert failed and all(c["model"] == "m-other" for c in failed)
    assert read_jsonl(d / "pool.jsonl")
    assert (d / "final.md").read_text()


class BadClusterer(FakeProvider):
    async def complete(self, spec, system, prompt):
        if "STAGE: cluster" in prompt:
            return Completion("I could not do that.", 10, 5)
        return await super().complete(spec, system, prompt)


def test_cluster_fallback_is_one_cluster_per_idea(recipe_dict, tmp_path):
    recipe_dict["stages"]["cross"] = False
    d = run(recipe_dict, tmp_path, Router(fake=BadClusterer()))
    clusters = json.loads((d / "clusters.json").read_text())
    assert len(clusters) == len(read_jsonl(d / "pool.jsonl")) == 27
    assert "cluster:fallback" in json.loads((d / "summary.json").read_text())["stages_skipped"]


def test_cross_ideas_inherit_source_angles(recipe_dict, tmp_path):
    d = run(recipe_dict, tmp_path)
    pool = {p["id"]: p for p in read_jsonl(d / "pool.jsonl")}
    for p in pool.values():
        if p["stage"] == "cross":
            assert set(p["angles"]) == {a for s in p["sources"] for a in pool[s]["angles"]}


def test_angles_are_proposed_when_missing(recipe_dict, tmp_path):
    del recipe_dict["angles"]
    recipe = parse_recipe(recipe_dict, require_angles=False)
    d = asyncio.run(run_recipe(recipe, tmp_path))
    calls = read_jsonl(d / "calls.jsonl")
    assert calls[0]["stage"] == "angles" and calls[0]["model"] == "m-claude"
    summary = json.loads((d / "summary.json").read_text())
    assert summary["stages_run"][:2] == ["angles", "spread"]
    assert len(summary["angles"]) == 6 and "angles:fallback" not in summary["stages_skipped"]
    assert [c["stage"] for c in calls].count("spread") == 6 * 3


def test_angles_fall_back_when_the_model_fails(recipe_dict, tmp_path):
    del recipe_dict["angles"]
    recipe = parse_recipe(recipe_dict, require_angles=False)
    d = asyncio.run(run_recipe(recipe, tmp_path, Router(fake=FakeProvider(fail_models={"m-claude"}))))
    summary = json.loads((d / "summary.json").read_text())
    assert "angles:fallback" in summary["stages_skipped"]
    assert len(summary["angles"]) == 6
    assert summary["ideas"] > 0
