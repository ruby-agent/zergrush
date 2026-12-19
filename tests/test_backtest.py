import asyncio
import json

import pytest
import yaml

from zergrush.backtest import combine, evaluate
from zergrush.cli import main
from zergrush.config import RecipeError, Target, load_recipe, parse_recipe, parse_truth
from zergrush.mcp import ZergServer
from zergrush.parse import parse_matches
from zergrush.providers import FakeProvider, Router
from zergrush.rank import Idea, rank_clusters
from zergrush.report import build_report
from zergrush.run import run_recipe

# Fake ideas look like "shared checklist: idea from gpt #0" or "weekly digest combined by claude #1".
# The fake matcher: target text inside the idea = full (the even-length family "claude" downgrades
# combined ideas to partial), a shared word of 5+ letters = partial.
TRUTH = {
    "targets": [
        {"id": "T1", "text": "shared checklist", "notes": "SENTINEL-NOTE-7f3"},
        {"id": "T2", "text": "a weekly newsletter"},
        {"id": "T3", "text": "a quarterly offsite"},
    ]
}


def read_jsonl(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


@pytest.fixture
def truth_file(tmp_path):
    p = tmp_path / "truth.yaml"
    p.write_text(yaml.safe_dump(TRUTH))
    return p


def run(recipe, tmp_path, provider=None):
    return asyncio.run(run_recipe(recipe, tmp_path / "runs", provider))


# ------------------------------------------------------------------ config


def test_truth_validation():
    assert [t.id for t in parse_truth(TRUTH)] == ["T1", "T2", "T3"]
    for bad in (None, {}, {"targets": []}, {"targets": [{"id": "T1"}]}, {"targets": [{"text": "x"}]},
                {"targets": [{"id": "T1", "text": "a"}, {"id": "T1", "text": "b"}]},
                {"targets": [{"id": "T1", "text": "a", "extra": 1}]}, {"targets": [{"id": "[x]", "text": "a"}]},
                {"targets": [{"id": "T1", "text": "a"}], "other": 1}):
        with pytest.raises(RecipeError):
            parse_truth(bad)


def test_recipe_truth_key_is_relative_to_the_recipe(recipe_dict, tmp_path, truth_file):
    rp = tmp_path / "recipe.yaml"
    rp.write_text(yaml.safe_dump({**recipe_dict, "truth": "truth.yaml"}))
    r = load_recipe(rp)
    assert [t.id for t in r.targets] == ["T1", "T2", "T3"]
    assert r.truth_path == str(truth_file.resolve())
    # --truth overrides the key, even when the key points nowhere
    rp.write_text(yaml.safe_dump({**recipe_dict, "truth": "missing.yaml"}))
    with pytest.raises(RecipeError):
        load_recipe(rp)
    assert load_recipe(rp, truth=truth_file).targets


def test_match_needs_two_families(recipe_dict, truth_file):
    recipe_dict["truth"] = str(truth_file)
    recipe_dict["stages"]["match"] = {"models": ["m-claude"]}
    with pytest.raises(RecipeError, match="famil"):
        parse_recipe(recipe_dict)
    recipe_dict["stages"]["match"] = {"judges": 1}
    with pytest.raises(RecipeError, match="at least 2"):
        parse_recipe(recipe_dict)
    recipe_dict["stages"]["match"] = {"judges": 3}
    assert parse_recipe(recipe_dict).match.judges == 3
    recipe_dict["stages"]["match"] = {"bogus": 1}
    with pytest.raises(RecipeError):
        parse_recipe(recipe_dict)


# ------------------------------------------------------------------ parsing


def test_parse_matches_forms():
    ideas, targets = {"I1", "I2"}, {"T1", "T2"}
    assert parse_matches('{"matches": [{"id": "I1", "targets": {"T1": "full", "T2": "none"}}]}', ideas, targets) \
        == {"I1": {"T1": "full"}}
    assert parse_matches('```json\n[{"idea": "I2", "target": "T2", "match": 0.5}]\n```', ideas, targets) \
        == {"I2": {"T2": "partial"}}
    assert parse_matches('{"matches": [{"id": "I1", "targets": [{"id": "T2", "level": "Partial"}]}]}',
                         ideas, targets) == {"I1": {"T2": "partial"}}
    assert parse_matches('{"matches": [{"id": "I1", "T1": "full", "T9": "full"}, {"id": "I7", "T1": "full"}]}',
                         ideas, targets) == {"I1": {"T1": "full"}}
    assert parse_matches('{"matches": []}', ideas, targets) == {}
    assert parse_matches("no json here", ideas, targets) is None


# ---------------------------------------------------------------- combining


def test_combine_rule():
    assert combine({"a": "full", "b": "full"}) == "full"
    assert combine({"a": "full", "b": "none"}) == "partial"
    assert combine({"a": "partial", "b": "none"}) == "partial"
    assert combine({"a": "none", "b": "none"}) == "none"
    assert combine({"a": "full"}) == "partial"  # one judge alone never makes a full match
    assert combine({"a": "full", "b": "full", "c": "partial"}) == "partial"


def _idea(n, stage="spread", model="m1", family="f1", angle="a1"):
    return Idea(f"I{n}", stage, "w", model, family, angle, f"idea {n}", [angle])


def test_evaluate_recall_ranks_and_agreement():
    pool = [_idea(1), _idea(2, model="m2", family="f2", angle="a2"), _idea(3, stage="cross", angle="cross"),
            _idea(4), _idea(5)]
    pool[2].angles = ["a1", "a2"]
    groups = [{"title": "big", "members": ["I1", "I2", "I4"]}, {"title": "small", "members": ["I3"]},
              {"title": "tiny", "members": ["I5"]}]
    clusters = rank_clusters(groups, pool)
    assert [c.title for c in clusters] == ["big", "small", "tiny"]
    targets = [Target("T1", "one"), Target("T2", "two"), Target("T3", "three")]
    v = {
        "I1": {"j1": {}, "j2": {}},
        "I2": {"j1": {"T1": "full"}, "j2": {"T1": "full"}},
        "I3": {"j1": {"T2": "partial"}, "j2": {"T1": "full"}},
        "I4": {"j1": {}, "j2": {}},
        "I5": {"j1": {}},  # the other judge's batch failed
    }
    bt = evaluate(targets, pool, clusters, v, [{"model": "j1", "family": "x"}], ks=(1, 2))
    t1, t2, t3 = bt["targets"]
    assert t1["found"] == "full" and t1["full_ideas"] == 1 and t1["partial_ideas"] == 1
    assert t1["models"] == ["m2"] and t1["families"] == ["f2"] and t1["angles"] == ["a2"]
    assert t1["stages"] == ["spread"] and (t1["cluster"], t1["cluster_rank"]) == ("C1", 1)
    assert t1["in_top"] == {"1": "full", "2": "full"}
    assert t2["found"] == "partial" and t2["stages"] == ["cross"] and t2["angles"] == ["a1", "a2"]
    assert (t2["cluster"], t2["cluster_rank"]) == ("C2", 2) and t2["in_top"] == {"1": "none", "2": "partial"}
    assert t3["found"] == "none" and t3["cluster"] == "" and t3["cluster_rank"] is None
    assert bt["not_found"] == ["T3"]
    assert bt["recall"]["all"] == {"full": 1, "partial": 2, "of": 3, "recall_full": 0.3333, "recall_partial": 0.6667}
    assert bt["recall"]["top1"]["partial"] == 1 and bt["recall"]["top2"]["partial"] == 2
    # 4 ideas seen by both judges x 3 targets; I3 disagrees on T1 and T2
    a = bt["agreement"]
    assert (a["pairs"], a["agreed"], a["pairs_with_match"], a["agreed_with_match"]) == (12, 10, 3, 1)
    assert sorted((d["idea"], d["target"]) for d in bt["disagreements"]) == [("I3", "T1"), ("I3", "T2")]


# ---------------------------------------------------------------- full runs


def test_backtest_run_with_fake(recipe_dict, tmp_path, truth_file):
    recipe_dict["truth"] = str(truth_file)
    d = run(parse_recipe(recipe_dict), tmp_path)
    calls = read_jsonl(d / "calls.jsonl")
    summary = json.loads((d / "summary.json").read_text())
    assert summary["stages_run"] == ["spread", "cross", "judge", "cluster", "match", "merge"]

    # Nobody but the matcher ever sees the truth.
    for c in calls:
        leaked = any(s in c["prompt"] for s in ("SENTINEL-NOTE-7f3", "a quarterly offsite", "TARGETS:"))
        assert leaked == (c["stage"] == "match"), c["stage"]
    match_calls = [c for c in calls if c["stage"] == "match"]
    assert {c["family"] for c in match_calls} == {"claude", "gpt"}  # first model of each family, two judges
    pool = read_jsonl(d / "pool.jsonl")
    assert len(match_calls) == 2 * -(-len(pool) // 30)
    for c in match_calls:  # blind: the listing carries ids and texts only, no angle or model name
        listing = c["prompt"].split("\nIDEAS:\n")[1].split("\n\nReply")[0]
        assert "angle-" not in listing and "m-gpt" not in listing and "m-claude" not in listing

    bt = json.loads((d / "backtest.json").read_text())
    t1, t2, t3 = bt["targets"]
    assert t1["found"] == "full" and t1["stages"] == ["spread"] and t1["cluster_rank"] >= 1
    assert t1["partial_ideas"] > 0  # cross ideas where the strict judge said partial
    assert t2["found"] == "partial" and t3["found"] == "none"
    assert bt["not_found"] == ["T3"]
    assert bt["recall"]["all"]["full"] == 1 and bt["recall"]["all"]["partial"] == 2
    assert bt["disagreements"] and 0 < bt["agreement"]["rate"] < 1
    assert bt["batches"] == {"ok": len(match_calls), "failed": 0}
    assert summary["backtest"]["recall_full"] == round(1 / 3, 4) and summary["backtest"]["not_found"] == 1

    report = build_report(d)
    assert "## Backtest" in report and "Targets nobody found" in report and "a quarterly offsite" in report
    assert "top 5 clusters" in report and "Judge agreement" in report


def test_no_truth_no_match(recipe_dict, tmp_path):
    d = run(parse_recipe(recipe_dict), tmp_path)
    assert not (d / "backtest.json").exists()
    assert "backtest" not in json.loads((d / "summary.json").read_text())
    assert "## Backtest" not in build_report(d)


def test_failed_judge_caps_at_partial(recipe_dict, tmp_path, truth_file):
    recipe_dict["truth"] = str(truth_file)
    provider = Router(fake=FakeProvider(fail_models={"m-gpt"}))
    d = run(parse_recipe(recipe_dict), tmp_path, provider)
    bt = json.loads((d / "backtest.json").read_text())
    assert bt["batches"]["failed"] > 0 and bt["batches"]["ok"] > 0
    assert [t["found"] for t in bt["targets"]] == ["partial", "partial", "none"]
    assert bt["agreement"]["rate"] is None
    assert "match:partial" in json.loads((d / "summary.json").read_text())["stages_skipped"]


def test_budget_stop_before_match(recipe_dict, tmp_path, truth_file):
    recipe_dict["truth"] = str(truth_file)
    recipe_dict["budget"] = {"max_calls": 5}
    d = run(parse_recipe(recipe_dict), tmp_path)
    summary = json.loads((d / "summary.json").read_text())
    assert summary["backtest"] is None and "match" in summary["stages_skipped"]
    assert "did not run" in build_report(d)


def test_cli_truth_flag(recipe_dict, tmp_path, truth_file, capsys):
    rp = tmp_path / "recipe.yaml"
    rp.write_text(yaml.safe_dump(recipe_dict))
    assert main(["run", str(rp), "--truth", str(truth_file), "--out", str(tmp_path / "out")]) == 0
    assert "backtest: recall full=1/3 partial=2/3  never found=1" in capsys.readouterr().out
    (run_dir,) = list((tmp_path / "out").iterdir())
    assert (run_dir / "backtest.json").exists() and "## Backtest" in (run_dir / "report.md").read_text()


def test_mcp_truth_path(recipe_dict, tmp_path, truth_file):
    models = {k: recipe_dict[k] for k in ("models", "stages")}
    mf = tmp_path / "models.yaml"
    mf.write_text(yaml.safe_dump(models))
    s = ZergServer(tmp_path / "runs", mf)

    def call(name, **args):
        resp = s.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
        return resp["result"]

    schema = next(t for t in s.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
                  if t["name"] == "zerg_start")
    assert "truth_path" in schema["inputSchema"]["properties"]
    assert call("zerg_start", task="t", truth_path=str(tmp_path / "nope.yaml"))["isError"]
    assert call("zerg_start", task="t", truth_path=str(truth_file), models=["m-claude"])["isError"]  # one family

    out = call("zerg_start", task="t", angles=["a1", "a2"], truth_path=str(truth_file))["structuredContent"]
    assert out["backtest_targets"] == 3
    s.runs[out["run_id"]].thread.join(timeout=30)
    st = call("zerg_status", run_id=out["run_id"])["structuredContent"]
    assert st["status"] == "done" and "match" in st["stages_done"]
    assert st["backtest"]["found_full"] == 1 and st["backtest"]["not_found"] == 1
    res = call("zerg_result", run_id=out["run_id"])
    assert res["structuredContent"]["backtest"]["targets"] == 3
    assert "Recall: 1/3 full, 2/3 partial; 1 target never found." in res["content"][0]["text"]
    recipe_copy = yaml.safe_load((tmp_path / "runs" / out["run_id"] / "recipe.yaml").read_text())
    assert recipe_copy["truth"] == str(truth_file.resolve())

    rp = tmp_path / "recipe.yaml"
    rp.write_text(yaml.safe_dump(recipe_dict))
    out = call("zerg_start", recipe_path=str(rp), truth_path=str(truth_file))["structuredContent"]
    s.runs[out["run_id"]].thread.join(timeout=30)
    assert call("zerg_status", run_id=out["run_id"])["structuredContent"]["backtest"]["targets"] == 3

    # A plain run has no backtest key at all.
    out = call("zerg_start", task="t", angles=["a1"])["structuredContent"]
    s.runs[out["run_id"]].thread.join(timeout=30)
    assert "backtest" not in call("zerg_status", run_id=out["run_id"])["structuredContent"]
