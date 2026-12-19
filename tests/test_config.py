from pathlib import Path

import pytest

from zergrush.config import RecipeError, load_recipe, parse_recipe

ROOT = Path(__file__).resolve().parent.parent


def test_example_recipe_loads():
    r = load_recipe(ROOT / "examples" / "ideas.yaml")
    assert r.angles and len(r.models) >= 3
    assert {m.api for m in r.models} == {"anthropic", "openai-responses", "openai-chat"}
    assert len({m.family for m in r.models}) >= 3
    assert r.budget.max_usd is not None


def test_defaults(recipe_dict):
    r = parse_recipe(recipe_dict)
    m = r.model("m-claude")
    assert m.model == "m-claude"
    assert m.cost(1_000_000, 1_000_000) == pytest.approx(6.0)
    assert r.budget.max_concurrency == 4


def test_base_url_defaults():
    r = parse_recipe(
        {
            "task": "x",
            "angles": ["a"],
            "models": [
                {"name": "a", "family": "f", "api": "anthropic"},
                {"name": "b", "family": "g", "api": "openai-chat", "base_url": "https://router.example/v1/"},
            ],
        }
    )
    assert r.model("a").base_url == "https://api.anthropic.com"
    assert r.model("b").base_url == "https://router.example/v1"


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda d: d.pop("task"), "task"),
        (lambda d: d["models"][0].update(api="grpc"), "api must be"),
        (lambda d: d["models"][1].update(name="m-claude"), "unique"),
        (lambda d: d["stages"]["merge"].update(model="nope"), "unknown model"),
        (lambda d: d["stages"]["spread"].update(models=["nope"]), "unknown model"),
        (lambda d: d["stages"].update(vote={}), "unknown"),
        (lambda d: d["stages"]["judge"].update(min_score=5), "unknown keys"),
        (lambda d: d.update(angles="not a list"), "angles"),
    ],
)
def test_validation_errors(recipe_dict, mutate, msg):
    mutate(recipe_dict)
    with pytest.raises(RecipeError, match=msg):
        parse_recipe(recipe_dict)


def test_stage_can_be_disabled(recipe_dict):
    recipe_dict["stages"]["cross"] = False
    assert parse_recipe(recipe_dict).cross.enabled is False


def test_angles_optional_only_when_asked(recipe_dict):
    del recipe_dict["angles"]
    with pytest.raises(RecipeError, match="angles"):
        parse_recipe(recipe_dict)
    assert parse_recipe(recipe_dict, require_angles=False).angles == []
