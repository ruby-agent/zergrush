"""Recipe loading and validation.

A recipe is one YAML file: the task, the angles, the models and the stages.
Everything has a default except ``task``, ``angles`` and ``models``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

APIS = ("anthropic", "openai-responses", "openai-chat", "fake")

DEFAULT_BASE_URLS = {
    "anthropic": "https://api.anthropic.com",
    "openai-responses": "https://api.openai.com/v1",
    "openai-chat": "https://api.openai.com/v1",
    "fake": "",
}


class RecipeError(ValueError):
    pass


@dataclass
class ModelSpec:
    name: str  # label used everywhere in logs and reports; unique per recipe
    family: str  # e.g. "claude", "gpt", "gemini"; judges never score their own family
    api: str
    model: str = ""  # provider model id; defaults to name
    base_url: str = ""
    key_env: str = ""
    price_in: float | None = None  # USD per 1M input tokens
    price_out: float | None = None  # USD per 1M output tokens
    max_concurrency: int | None = None
    max_tokens: int = 2000
    temperature: float | None = None  # only sent when set; some models reject it
    timeout: float = 120.0
    extra: dict[str, Any] = field(default_factory=dict)  # merged into request body

    def __post_init__(self) -> None:
        if self.api not in APIS:
            raise RecipeError(f"model {self.name!r}: api must be one of {APIS}, got {self.api!r}")
        if not self.model:
            self.model = self.name
        if not self.base_url:
            self.base_url = DEFAULT_BASE_URLS[self.api]
        self.base_url = self.base_url.rstrip("/")

    @property
    def priced(self) -> bool:
        return self.price_in is not None and self.price_out is not None

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return ((self.price_in or 0.0) * tokens_in + (self.price_out or 0.0) * tokens_out) / 1e6

    def api_key(self) -> str:
        if not self.key_env:
            return ""
        return os.environ.get(self.key_env, "")


@dataclass
class StageSpread:
    enabled: bool = True
    teams: int = 1  # independent repeats of the angles x models grid
    ideas_per_call: int = 3
    models: list[str] = field(default_factory=list)  # empty = all models


@dataclass
class StageCross:
    enabled: bool = True
    workers: int = 4
    combos: int = 5  # new combinations per worker
    models: list[str] = field(default_factory=list)


@dataclass
class StageJudge:
    enabled: bool = True
    critics_per_idea: int = 2
    batch_size: int = 25
    max_tokens: int = 4000  # per call; overrides the model's max_tokens
    models: list[str] = field(default_factory=list)


@dataclass
class StageCluster:
    enabled: bool = True
    model: str = ""  # empty = first model
    max_tokens: int = 12000  # the whole pool's grouping comes back in one answer


@dataclass
class StageMerge:
    enabled: bool = True
    max_tokens: int = 6000
    model: str = ""
    top_k: int = 10  # clusters shown to the merger


@dataclass
class Budget:
    max_usd: float | None = None
    max_calls: int | None = None
    max_concurrency: int = 4  # per model, unless the model overrides it
    max_total_concurrency: int | None = None  # across all models (e.g. a router's per-key limit)


@dataclass
class Recipe:
    task: str
    angles: list[str]
    models: list[ModelSpec]
    name: str = "run"
    context: str = ""  # facts every worker sees, after the task
    spread: StageSpread = field(default_factory=StageSpread)
    cross: StageCross = field(default_factory=StageCross)
    judge: StageJudge = field(default_factory=StageJudge)
    cluster: StageCluster = field(default_factory=StageCluster)
    merge: StageMerge = field(default_factory=StageMerge)
    budget: Budget = field(default_factory=Budget)
    log_prompts: bool = True
    seed: int = 0

    def model(self, name: str) -> ModelSpec:
        for m in self.models:
            if m.name == name:
                return m
        raise RecipeError(f"unknown model {name!r}")

    def pick(self, names: list[str]) -> list[ModelSpec]:
        return [self.model(n) for n in names] if names else list(self.models)


def _build(cls, data: Any, where: str):
    if data is None:
        return cls()
    if data is False and "enabled" in cls.__dataclass_fields__:
        return cls(enabled=False)
    if not isinstance(data, dict):
        raise RecipeError(f"{where}: expected a mapping")
    if "models" in data and isinstance(data["models"], str):
        data = {**data, "models": [data["models"]]}
    known = set(cls.__dataclass_fields__)
    unknown = set(data) - known
    if unknown:
        raise RecipeError(f"{where}: unknown keys {sorted(unknown)}")
    try:
        return cls(**data)
    except TypeError as e:
        raise RecipeError(f"{where}: {e}") from None


def parse_recipe(data: dict[str, Any], require_angles: bool = True) -> Recipe:
    """Validate a recipe mapping.

    With ``require_angles=False`` the angles may be empty; the run then asks
    the first model to propose them before the spread.
    """
    if not isinstance(data, dict):
        raise RecipeError("recipe must be a mapping")
    for key in ("task", "angles", "models") if require_angles else ("task", "models"):
        if not data.get(key):
            raise RecipeError(f"recipe needs a non-empty {key!r}")
    data = {**data, "angles": data.get("angles") or []}
    if not isinstance(data["angles"], list) or not all(isinstance(a, str) for a in data["angles"]):
        raise RecipeError("angles must be a list of strings")

    models = []
    for i, m in enumerate(data["models"]):
        if not isinstance(m, dict):
            raise RecipeError(f"models[{i}] must be a mapping")
        for key in ("name", "family", "api"):
            if not m.get(key):
                raise RecipeError(f"models[{i}] needs {key!r}")
        models.append(_build(ModelSpec, m, f"models[{i}]"))
    names = [m.name for m in models]
    if len(set(names)) != len(names):
        raise RecipeError("model names must be unique")

    stages = data.get("stages") or {}
    unknown = set(stages) - {"spread", "cross", "judge", "cluster", "merge"}
    if unknown:
        raise RecipeError(f"stages: unknown {sorted(unknown)}")
    known_top = {"task", "angles", "models", "name", "context", "stages", "budget", "log_prompts", "seed"}
    unknown = set(data) - known_top
    if unknown:
        raise RecipeError(f"unknown top-level keys {sorted(unknown)}")

    recipe = Recipe(
        task=str(data["task"]).strip(),
        angles=list(data["angles"]),
        models=models,
        name=str(data.get("name", "run")),
        context=str(data.get("context", "") or "").strip(),
        spread=_build(StageSpread, stages.get("spread"), "stages.spread"),
        cross=_build(StageCross, stages.get("cross"), "stages.cross"),
        judge=_build(StageJudge, stages.get("judge"), "stages.judge"),
        cluster=_build(StageCluster, stages.get("cluster"), "stages.cluster"),
        merge=_build(StageMerge, stages.get("merge"), "stages.merge"),
        budget=_build(Budget, data.get("budget"), "budget"),
        log_prompts=bool(data.get("log_prompts", True)),
        seed=int(data.get("seed", 0)),
    )
    # Validate model references early, so a typo fails before any money is spent.
    for stage in (recipe.spread, recipe.cross, recipe.judge):
        recipe.pick(stage.models)
    for stage in (recipe.cluster, recipe.merge):
        if stage.model:
            recipe.model(stage.model)
    return recipe


def load_recipe(path: str | Path) -> Recipe:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return parse_recipe(data)
