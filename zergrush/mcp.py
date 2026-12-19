"""MCP server over stdio: start swarm runs from an agent and collect the results.

JSON-RPC 2.0, one message per line, standard library only. A run takes
minutes, so the tools are asynchronous: ``zerg_start`` returns a run id at
once and the run goes on in a background thread; ``zerg_status`` polls it,
``zerg_result`` fetches the answer, ``zerg_list`` shows recent runs.

Runs live in ``--runs-dir`` exactly as with ``zergrush run``, so a run started
here can be reported with ``zergrush report`` and is still listed after the
server restarts.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import re
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable

import yaml

from zergrush import __version__
from zergrush.config import Recipe, RecipeError, load_recipe, parse_recipe
from zergrush.providers import Provider
from zergrush.report import build_report
from zergrush.run import ANGLES_TO_PROPOSE, Swarm

PROTOCOL_VERSION = "2025-06-18"
MODELS_FILE_KEYS = {"models", "budget", "stages", "log_prompts"}
STAGES = ["angles", "spread", "cross", "judge", "cluster", "match", "merge"]

# JSON-RPC error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class ToolError(Exception):
    """A problem with tool arguments or state; reported to the agent as an isError result."""


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class RunState:
    run_id: str
    dir: Path
    swarm: Swarm
    task: str
    started: float = field(default_factory=time.time)
    finished: float | None = None
    status: str = "running"  # running | done | failed
    error: str = ""
    thread: threading.Thread | None = None


def load_models_file(path: str | Path) -> dict[str, Any]:
    """Read and validate a models file: ``models:`` plus optional ``budget:``/``stages:`` defaults."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise RecipeError(f"{path}: expected a mapping with a 'models' list")
    unknown = set(data) - MODELS_FILE_KEYS
    if unknown:
        raise RecipeError(f"{path}: unknown keys {sorted(unknown)} (allowed: {sorted(MODELS_FILE_KEYS)})")
    parse_recipe({**data, "task": "check"}, require_angles=False)  # same validation as a recipe
    return data


def _slug(text: str, words: int = 4) -> str:
    return "-".join(re.findall(r"[A-Za-z0-9]+", text)[:words]).lower() or "run"


def _restrict_stages(stages: dict[str, Any], names: set[str]) -> dict[str, Any]:
    """Drop stage model references that are not among the chosen models."""
    out = copy.deepcopy(stages)
    for key, st in out.items():
        if not isinstance(st, dict):
            continue
        if "models" in st:
            ms = [st["models"]] if isinstance(st["models"], str) else list(st["models"] or [])
            st["models"] = [m for m in ms if m in names]
        if st.get("model") and st["model"] not in names:
            del st["model"]
    return out


class ZergServer:
    def __init__(
        self,
        runs_dir: str | Path,
        models_path: str | Path | None = None,
        provider: Provider | None = None,
        dry_run: bool = False,
    ):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.models_path = Path(models_path) if models_path else None
        self.models_file = load_models_file(self.models_path) if self.models_path else None
        self.provider = provider
        self.dry_run = dry_run
        self.runs: dict[str, RunState] = {}
        self.lock = threading.Lock()
        self.tools: dict[str, tuple[dict[str, Any], Callable[[dict[str, Any]], dict[str, Any]]]] = {
            "zerg_start": (self._start_schema(), self.zerg_start),
            "zerg_status": (STATUS_SCHEMA, self.zerg_status),
            "zerg_result": (RESULT_SCHEMA, self.zerg_result),
            "zerg_list": (LIST_SCHEMA, self.zerg_list),
        }

    # ------------------------------------------------------------ JSON-RPC

    def handle(self, msg: Any) -> dict[str, Any] | None:
        """Handle one decoded message; return the response, or None for notifications."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return _error(None, INVALID_REQUEST, "expected a JSON-RPC 2.0 object")
        if "method" not in msg:
            return None  # a response to a request we never send; ignore
        is_request = "id" in msg
        mid = msg.get("id")
        method = msg["method"]
        params = msg.get("params") or {}
        try:
            if not isinstance(params, dict):
                raise RpcError(INVALID_PARAMS, "params must be an object")
            if method == "initialize":
                result = self._initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": [schema for schema, _ in self.tools.values()]}
            elif method == "tools/call":
                result = self._call_tool(params)
            elif method.startswith("notifications/"):
                return None  # initialized, cancelled, ...: nothing to do
            else:
                raise RpcError(METHOD_NOT_FOUND, f"method not found: {method}")
        except RpcError as e:
            return _error(mid, e.code, str(e)) if is_request else None
        except Exception as e:  # never let one bad message kill the server
            traceback.print_exc(file=sys.stderr)
            return _error(mid, INTERNAL_ERROR, f"{type(e).__name__}: {e}") if is_request else None
        return {"jsonrpc": "2.0", "id": mid, "result": result} if is_request else None

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "zergrush", "title": "zergrush swarm", "version": __version__},
            "instructions": (
                "zergrush puts many different LLMs on one open question and returns the ideas that several "
                "of them reached independently. Runs take minutes: zerg_start, then poll zerg_status until "
                "done, then zerg_result."
            ),
        }

    def _call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if name not in self.tools:
            raise RpcError(INVALID_PARAMS, f"unknown tool: {name}")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            raise RpcError(INVALID_PARAMS, "arguments must be an object")
        try:
            return self.tools[name][1](args)
        except ToolError as e:
            return {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}

    def serve(self, stdin: BinaryIO, stdout: BinaryIO) -> None:
        for raw in stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                resp: dict[str, Any] | None = _error(None, PARSE_ERROR, f"parse error: {e}")
            else:
                resp = self.handle(msg)
            if resp is not None:
                stdout.write(json.dumps(resp, ensure_ascii=False).encode("utf-8") + b"\n")
                stdout.flush()

    # --------------------------------------------------------------- tools

    def _start_schema(self) -> dict[str, Any]:
        models_note = ""
        if self.models_file:
            listed = ", ".join(f"{m['name']} ({m['family']})" for m in self.models_file["models"])
            models_note = f" Available models: {listed}."
            default_usd = (self.models_file.get("budget") or {}).get("max_usd")
            if default_usd is not None:
                models_note += f" Default budget: ${default_usd} per run."
        else:
            models_note = " This server has no models file, so only recipe_path runs are possible."
        return {
            "name": "zerg_start",
            "title": "Start a swarm run",
            "description": (
                "Put a swarm of different LLMs (several model families, each thinking from several angles) "
                "on one open question, let them build on each other's ideas, and get back the ideas that "
                "many of them reached independently. Use it when you want many different minds on one open "
                "question: ideas, options, risks, names, approaches, ways something could fail, where "
                "breadth and surprise matter more than a single careful answer. Do not use it for facts, "
                "calculations, code, or questions with one right answer.\n\n"
                "A run makes tens to a few hundred short model calls, takes several minutes and costs real "
                "money (cap it with max_usd). This tool returns at once with a run_id. Then call "
                "zerg_status every 30-60 seconds until done is true, and read the answer with zerg_result. "
                "You can keep working on other things meanwhile.\n\n"
                "Workers see only task and context, nothing of your conversation: write the task as a "
                "self-contained brief and put every fact they need into context." + models_note
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "The open question or brief, self-contained. Required unless recipe_path is given.",
                    },
                    "context": {
                        "type": "string",
                        "description": "Facts and constraints every worker sees: who, where, what was tried, limits.",
                    },
                    "angles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Optional vantage points; every model answers once per angle. One sentence each, "
                            "as different as possible, e.g. 'You are a first-time user in a hurry', 'Assume "
                            "the obvious fix was tried last year and failed', 'Find the cheapest path'. "
                            f"4-8 work well. If omitted, the first model proposes {ANGLES_TO_PROPOSE}."
                        ),
                    },
                    "models": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Names from the models file to use. Omit to use all; more families = more diversity.",
                    },
                    "max_usd": {
                        "type": "number",
                        "description": "Budget cap for this run in USD. The run stops cleanly and keeps its results when reached.",
                    },
                    "recipe_path": {
                        "type": "string",
                        "description": (
                            "Instead of task: path to an existing zergrush recipe YAML to run as is "
                            "(only max_usd and truth_path can be combined with it)."
                        ),
                    },
                    "truth_path": {
                        "type": "string",
                        "description": (
                            "Backtest only: path to a truth YAML (targets: [{id, text, notes}]) of what really "
                            "happened. The workers never see it; blind matcher judges from two families check "
                            "the pool against it, and the result reports recall and which targets nobody found."
                        ),
                    },
                },
            },
            "annotations": {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": True},
        }

    def zerg_start(self, args: dict[str, Any]) -> dict[str, Any]:
        max_usd = args.get("max_usd")
        if max_usd is not None and (isinstance(max_usd, bool) or not isinstance(max_usd, (int, float)) or max_usd <= 0):
            raise ToolError("max_usd must be a positive number")
        truth_path = args.get("truth_path")
        if truth_path is not None and (not isinstance(truth_path, str) or not truth_path.strip()):
            raise ToolError("truth_path must be a non-empty path")
        if args.get("recipe_path"):
            extra = [k for k in ("task", "context", "angles", "models") if args.get(k)]
            if extra:
                raise ToolError(f"recipe_path runs the file as is; drop {extra} or use task instead")
            path = Path(str(args["recipe_path"])).expanduser()
            try:
                recipe = load_recipe(path, truth=truth_path)
            except (OSError, RecipeError, yaml.YAMLError) as e:
                raise ToolError(f"cannot load recipe {path}: {e}") from None
            data = None
            recipe_yaml = path.read_text(encoding="utf-8")
        else:
            recipe, data = self._build_recipe(args)
            recipe_yaml = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
        if max_usd is not None:
            recipe.budget.max_usd = float(max_usd)
        if self.dry_run:
            for m in recipe.models:
                m.api, m.key_env = "fake", ""

        swarm = Swarm(recipe, self.runs_dir, self.provider)
        (swarm.dir / "recipe.yaml").write_text(recipe_yaml, encoding="utf-8")
        state = RunState(swarm.run_id, swarm.dir, swarm, recipe.task)
        # Angles proposed during the run are written back into the recipe copy afterwards.
        fill_angles = data if data is not None and not data["angles"] else None
        state.thread = threading.Thread(target=self._run, args=(state, fill_angles), daemon=True)
        with self.lock:
            self.runs[state.run_id] = state
        state.thread.start()
        out = {
            "run_id": state.run_id,
            "status": "running",
            "models": [m.name for m in recipe.models],
            "angles": recipe.angles or f"{ANGLES_TO_PROPOSE} to be proposed by {recipe.models[0].name}",
            "max_usd": recipe.budget.max_usd,
            "run_dir": str(state.dir),
            **({"backtest_targets": len(recipe.targets)} if recipe.targets else {}),
            "next": "Call zerg_status with this run_id every 30-60 seconds until done is true, then zerg_result.",
        }
        return _json_result(out)

    def _build_recipe(self, args: dict[str, Any]) -> tuple[Recipe, dict[str, Any]]:
        if self.models_file is None:
            raise ToolError("this server was started without --models; pass recipe_path instead")
        task = args.get("task")
        if not isinstance(task, str) or not task.strip():
            raise ToolError("task is required (a non-empty string), or give recipe_path")
        context = args.get("context") or ""
        if not isinstance(context, str):
            raise ToolError("context must be a string")
        angles = args.get("angles") or []
        if not isinstance(angles, list) or not all(isinstance(a, str) and a.strip() for a in angles):
            raise ToolError("angles must be a list of non-empty strings")
        mf = self.models_file
        available = [m["name"] for m in mf["models"]]
        chosen = args.get("models") or available
        if not isinstance(chosen, list) or not all(isinstance(n, str) for n in chosen):
            raise ToolError("models must be a list of model names")
        unknown = [n for n in chosen if n not in available]
        if unknown:
            raise ToolError(f"unknown models {unknown}; available: {available}")
        data: dict[str, Any] = {
            "name": _slug(task),
            "task": task.strip(),
            "context": context.strip(),
            "angles": [a.strip() for a in angles],
            "models": [copy.deepcopy(m) for m in mf["models"] if m["name"] in chosen],
            "stages": _restrict_stages(mf.get("stages") or {}, set(chosen)),
            "budget": copy.deepcopy(mf.get("budget") or {}),
        }
        if "log_prompts" in mf:
            data["log_prompts"] = mf["log_prompts"]
        if args.get("max_usd") is not None:
            data["budget"]["max_usd"] = float(args["max_usd"])
        if args.get("truth_path"):
            data["truth"] = str(Path(args["truth_path"]).expanduser().resolve())
        try:
            return parse_recipe(data, require_angles=False), data
        except RecipeError as e:
            raise ToolError(f"bad run settings: {e}") from None

    def _run(self, state: RunState, fill_angles: dict[str, Any] | None) -> None:
        swarm = state.swarm
        try:
            asyncio.run(swarm.run())
            (state.dir / "report.md").write_text(build_report(state.dir), encoding="utf-8")
            state.status = "done"
        except BaseException as e:  # noqa: BLE001 - report every failure through zerg_status
            traceback.print_exc(file=sys.stderr)
            state.error = f"{type(e).__name__}: {e}"
            state.status = "failed"
        finally:
            if fill_angles is not None and swarm.recipe.angles:
                data = {**fill_angles, "angles": list(swarm.recipe.angles)}
                try:
                    (state.dir / "recipe.yaml").write_text(
                        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
                    )
                except OSError:
                    pass
            state.finished = time.time()

    def _run_dir(self, args: dict[str, Any]) -> tuple[str, Path]:
        run_id = args.get("run_id")
        if not isinstance(run_id, str) or not run_id or "/" in run_id or "\\" in run_id or run_id.startswith("."):
            raise ToolError("run_id is required (as returned by zerg_start or zerg_list)")
        d = self.runs_dir / run_id
        if run_id not in self.runs and not d.is_dir():
            raise ToolError(f"no run {run_id!r} in {self.runs_dir}; see zerg_list")
        return run_id, d

    def _status(self, run_id: str, d: Path) -> dict[str, Any]:
        state = self.runs.get(run_id)
        summary_path = d / "summary.json"
        if state is not None and state.status == "running":
            sw = state.swarm
            stage = sw.stage
            out: dict[str, Any] = {
                "run_id": run_id,
                "status": "running",
                "done": False,
                "stage": stage or ("finishing" if sw.done else "starting"),
                "stage_number": f"{STAGES.index(stage) + 1}/{len(STAGES)}" if stage in STAGES else "",
                "stages_done": list(sw.stages_run),
                "calls": sw.calls_done,
                "errors": sw.errors,
                "cost_usd": round(sw.ledger.spent, 4),
                "max_usd": sw.recipe.budget.max_usd,
                "ideas": len(sw.pool),
                "elapsed_s": round(time.time() - state.started),
                "next": "Still running. Call zerg_status again in 30-60 seconds.",
            }
            return out
        if not summary_path.exists():
            status = "failed" if state is not None else "interrupted"
            return {
                "run_id": run_id,
                "status": status,
                "done": True,
                "error": state.error if state else "the server stopped before this run finished",
                "calls": len(_read_jsonl(d / "calls.jsonl")),
            }
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        calls = _read_jsonl(d / "calls.jsonl")
        out = {
            "run_id": run_id,
            "status": state.status if state is not None else "done",
            "done": True,
            "stage": "",
            "stages_done": summary.get("stages_run", []),
            "stages_skipped": summary.get("stages_skipped", {}),
            "calls": len(calls),
            "errors": sum(1 for c in calls if c.get("error") and not c["error"].startswith("budget:")),
            "cost_usd": round(summary.get("cost_usd", 0.0), 4),
            "ideas": summary.get("ideas", 0),
            "clusters": summary.get("clusters", 0),
            "stopped_by_budget": summary.get("stopped_by_budget", False),
        }
        if summary.get("stopped_by_budget"):
            out["budget_reason"] = summary.get("budget_reason", "")
        if summary.get("truth_path"):
            out["backtest"] = summary.get("backtest")  # None when the match stage did not run
        if state is not None:
            out["elapsed_s"] = round((state.finished or time.time()) - state.started)
            if state.error:
                out["error"] = state.error
        out["next"] = "Call zerg_result for the final answer and the top clusters."
        return out

    def zerg_status(self, args: dict[str, Any]) -> dict[str, Any]:
        run_id, d = self._run_dir(args)
        return _json_result(self._status(run_id, d))

    def zerg_result(self, args: dict[str, Any]) -> dict[str, Any]:
        run_id, d = self._run_dir(args)
        top = args.get("top", 10)
        if isinstance(top, bool) or not isinstance(top, int) or top < 1:
            raise ToolError("top must be a positive integer")
        st = self._status(run_id, d)
        if st["status"] == "running":
            st["next"] = "Not finished yet. Call zerg_status again in 30-60 seconds, then zerg_result."
            return _json_result(st)
        if not (d / "summary.json").exists():
            raise ToolError(f"run {run_id} has no results: {st.get('error', st['status'])}")
        clusters = json.loads((d / "clusters.json").read_text(encoding="utf-8"))
        final = (d / "final.md").read_text(encoding="utf-8").strip() if (d / "final.md").exists() else ""
        text = _result_markdown(run_id, d, st, clusters, final, top)
        structured = {
            "run_id": run_id,
            "status": st["status"],
            "done": True,
            "cost_usd": st["cost_usd"],
            "calls": st["calls"],
            "final": final,
            "clusters": [
                {k: c.get(k) for k in ("id", "title", "size", "angles", "families", "rank_score", "critic_mean")}
                for c in clusters[:top]
            ],
            "report_path": str(d / "report.md"),
        }
        if "backtest" in st:
            structured["backtest"] = st["backtest"]
        return {"content": [{"type": "text", "text": text}], "structuredContent": structured}

    def zerg_list(self, args: dict[str, Any]) -> dict[str, Any]:
        limit = args.get("limit", 20)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ToolError("limit must be a positive integer")
        ids = {p.name for p in self.runs_dir.iterdir() if p.is_dir() and (p / "calls.jsonl").exists()}
        ids |= set(self.runs)
        runs = []
        for run_id in sorted(ids, reverse=True)[:limit]:
            d = self.runs_dir / run_id
            st = self._status(run_id, d)
            runs.append({
                "run_id": run_id,
                "status": st["status"],
                "stage": st.get("stage", ""),
                "task": _task_of(d, self.runs.get(run_id)),
                "calls": st.get("calls", 0),
                "cost_usd": st.get("cost_usd"),
                "ideas": st.get("ideas"),
            })
        return _json_result({"runs_dir": str(self.runs_dir), "runs": runs})


# ------------------------------------------------------------------ schemas

_RUN_ID = {"type": "string", "description": "The run_id returned by zerg_start or zerg_list."}

STATUS_SCHEMA = {
    "name": "zerg_status",
    "title": "Swarm run status",
    "description": (
        "Check a zergrush run started with zerg_start: current stage (angles, spread, cross, judge, "
        "cluster, match, merge), calls so far, cost, error count and whether it is done. Runs take minutes; poll "
        "every 30-60 seconds, and when done is true call zerg_result. Errors on single calls are normal "
        "and do not stop the run."
    ),
    "inputSchema": {"type": "object", "properties": {"run_id": _RUN_ID}, "required": ["run_id"]},
    "annotations": {"readOnlyHint": True, "openWorldHint": False},
}

RESULT_SCHEMA = {
    "name": "zerg_result",
    "title": "Swarm run result",
    "description": (
        "Get the outcome of a finished zergrush run: the merged final answer (citing clusters like [C1]), a "
        "table of the top clusters ranked by how many independent sources (angles x model families) reached "
        "them, and the cost. Large clusters are where the swarm converged; small clusters from one model are "
        "often the surprising ideas, worth a look too. If the run is still going this returns its status "
        "instead; poll zerg_status first."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "run_id": _RUN_ID,
            "top": {"type": "integer", "minimum": 1, "default": 10, "description": "How many clusters to list."},
        },
        "required": ["run_id"],
    },
    "annotations": {"readOnlyHint": True, "openWorldHint": False},
}

LIST_SCHEMA = {
    "name": "zerg_list",
    "title": "Recent swarm runs",
    "description": (
        "List recent zergrush runs in this server's runs directory, newest first, with status (running, "
        "done, failed, interrupted), task, calls and cost. Use it to find a run_id you lost or to reuse an "
        "earlier result instead of starting a new run."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {"limit": {"type": "integer", "minimum": 1, "default": 20, "description": "How many runs."}},
    },
    "annotations": {"readOnlyHint": True, "openWorldHint": False},
}


# ------------------------------------------------------------------ helpers


def _error(mid: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


def _json_result(obj: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(obj, ensure_ascii=False, indent=1)}],
        "structuredContent": obj,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line being written right now
    return out


def _task_of(d: Path, state: RunState | None, n: int = 120) -> str:
    task = state.task if state else ""
    if not task and (d / "recipe.yaml").exists():
        try:
            task = str((yaml.safe_load((d / "recipe.yaml").read_text(encoding="utf-8")) or {}).get("task", ""))
        except (OSError, yaml.YAMLError, AttributeError):
            task = ""
    task = " ".join(task.split())
    return task if len(task) <= n else task[: n - 1] + "…"


def _cell(v: Any) -> str:
    return str(v).replace("|", "\\|").replace("\n", " ")


def _result_markdown(run_id: str, d: Path, st: dict[str, Any], clusters: list[dict], final: str, top: int) -> str:
    out = [f"# zergrush run {run_id}", ""]
    line = f"{st['ideas']} ideas, {st['clusters']} clusters, {st['calls']} calls, ${st['cost_usd']:.4f}."
    if st.get("stopped_by_budget"):
        line += f" Stopped by budget ({st.get('budget_reason', '')}); results are partial."
    if st.get("errors"):
        line += f" {st['errors']} calls failed."
    out += [line, "", "## Final answer", "", final or "_No final answer (merge did not run)._", ""]
    out += [
        f"## Top {min(top, len(clusters))} clusters",
        "",
        "Ranked by size × source diversity (distinct angles × distinct model families). "
        "Critic score is shown, never used to rank.",
        "",
        "| # | cluster | size | angles | families | rank | critic | models |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, c in enumerate(clusters[:top], 1):
        critic = f"{c['critic_mean']:.1f}" if c.get("critic_mean") is not None else "–"
        out.append(
            f"| {n} | **{c['id']}** {_cell(c['title'])} | {c['size']} | {len(c['angles'])} | "
            f"{len(c['families'])} | {c['rank_score']} | {critic} | {_cell(', '.join(c['models']))} |"
        )
    if len(clusters) > top:
        out.append(f"\n…and {len(clusters) - top} more clusters.")
    bt = st.get("backtest")
    if bt:
        out += ["", "## Backtest", "", _backtest_line(bt) + f" Per target: {d / 'backtest.json'}"]
    elif "backtest" in st:
        out += ["", "## Backtest", "", "The match stage did not run, so there is no backtest."]
    out += ["", f"Full report with every model and angle: {d / 'report.md'}"]
    return "\n".join(out)


def _backtest_line(bt: dict[str, Any]) -> str:
    n = bt["targets"]
    return (
        f"Recall: {bt['found_full']}/{n} full, {bt['found_partial']}/{n} partial; "
        f"{bt['not_found']} target{'' if bt['not_found'] == 1 else 's'} never found."
    )


# --------------------------------------------------------------------- entry


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--runs-dir", default="runs", help="directory for run folders (default: runs)")
    p.add_argument("--models", help="models file: models plus optional budget/stages defaults")
    p.add_argument("--dry-run", action="store_true", help="use the offline fake provider for every model")


def serve_args(args: argparse.Namespace) -> int:
    try:
        server = ZergServer(args.runs_dir, args.models, dry_run=args.dry_run)
    except (OSError, RecipeError, yaml.YAMLError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # stdout carries the protocol; any stray print goes to stderr
    try:
        server.serve(stdin, stdout)
    except KeyboardInterrupt:
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="zergrush-mcp", description="zergrush MCP server over stdio.")
    add_arguments(p)
    return serve_args(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
