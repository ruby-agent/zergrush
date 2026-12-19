import copy

import pytest

BASE = {
    "name": "t",
    "task": "Find initiatives people would start on their own.",
    "context": "Fact one. Fact two.",
    "angles": ["angle-a", "angle-b", "angle-c"],
    "models": [
        {"name": "m-claude", "family": "claude", "api": "fake", "price_in": 1.0, "price_out": 5.0},
        {"name": "m-gpt", "family": "gpt", "api": "fake", "price_in": 1.0, "price_out": 5.0},
        {"name": "m-other", "family": "other", "api": "fake", "price_in": 1.0, "price_out": 5.0},
    ],
    "stages": {
        "spread": {"teams": 1, "ideas_per_call": 3},
        "cross": {"workers": 2, "combos": 2},
        "judge": {"critics_per_idea": 2, "batch_size": 10},
        "cluster": {"model": "m-claude"},
        "merge": {"model": "m-claude"},
    },
}


@pytest.fixture
def recipe_dict():
    return copy.deepcopy(BASE)
