import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml

from zergrush.mcp import PROTOCOL_VERSION, ZergServer, main
from zergrush.providers import FakeProvider, Router

ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "models": [
        {"name": "m-claude", "family": "claude", "api": "fake", "price_in": 1.0, "price_out": 5.0},
        {"name": "m-gpt", "family": "gpt", "api": "fake", "price_in": 1.0, "price_out": 5.0},
        {"name": "m-other", "family": "other", "api": "fake", "price_in": 1.0, "price_out": 5.0},
    ],
    "stages": {
        "cross": {"workers": 2, "combos": 2},
        "cluster": {"model": "m-gpt"},
        "merge": {"model": "m-gpt"},
    },
    "budget": {"max_usd": 5.0},
}


@pytest.fixture
def models_file(tmp_path):
    p = tmp_path / "models.yaml"
    p.write_text(yaml.safe_dump(MODELS))
    return p


# ------------------------------------------------------------ over stdio


class Client:
    def __init__(self, args):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "zergrush", "mcp", *args],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=ROOT,
        )
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.next_id = 0

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line)

    def send(self, msg):
        self.proc.stdin.write(json.dumps(msg).encode() + b"\n")
        self.proc.stdin.flush()

    def request(self, method, params=None):
        self.next_id += 1
        self.send({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params or {}})
        resp = json.loads(self.lines.get(timeout=20))
        assert resp["id"] == self.next_id
        return resp

    def tool(self, name, **arguments):
        resp = self.request("tools/call", {"name": name, "arguments": arguments})
        assert "result" in resp, resp
        return resp["result"]

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


def test_full_session_over_stdio(tmp_path, models_file):
    c = Client(["--runs-dir", str(tmp_path / "runs"), "--models", str(models_file)])
    try:
        init = c.request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                        "clientInfo": {"name": "test", "version": "0"}})
        assert init["result"]["protocolVersion"] == "2025-06-18"
        assert "tools" in init["result"]["capabilities"]
        c.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert c.request("ping")["result"] == {}

        tools = {t["name"]: t for t in c.request("tools/list")["result"]["tools"]}
        assert set(tools) == {"zerg_start", "zerg_status", "zerg_result", "zerg_list"}
        start_desc = tools["zerg_start"]["description"]
        assert "many different minds" in start_desc and "minutes" in start_desc and "zerg_status" in start_desc
        assert "m-claude (claude)" in start_desc
        assert all(t["inputSchema"]["type"] == "object" for t in tools.values())

        started = c.tool("zerg_start", task="Name a new public library for teenagers.",
                         context="Small town, two staff.")["structuredContent"]
        assert started["status"] == "running"
        run_id = started["run_id"]

        deadline = time.time() + 30
        while True:
            st = c.tool("zerg_status", run_id=run_id)["structuredContent"]
            assert {"stage", "calls", "cost_usd", "errors", "done"} <= set(st)
            if st["done"]:
                break
            assert time.time() < deadline, st
            time.sleep(0.05)
        assert st["status"] == "done" and st["errors"] == 0
        assert st["stages_done"] == ["angles", "spread", "cross", "judge", "cluster", "merge"]
        assert st["cost_usd"] > 0

        res = c.tool("zerg_result", run_id=run_id, top=3)
        text = res["content"][0]["text"]
        assert "## Final answer" in text and "[C1]" in text
        assert "| 1 | **C1**" in text and "| 4 |" not in text
        assert "$" in text
        assert res["structuredContent"]["cost_usd"] == st["cost_usd"]
        assert len(res["structuredContent"]["clusters"]) == 3

        listed = c.tool("zerg_list")["structuredContent"]["runs"]
        assert [r["run_id"] for r in listed] == [run_id]
        assert listed[0]["status"] == "done" and listed[0]["task"].startswith("Name a new")

        run_dir = tmp_path / "runs" / run_id
        for name in ("calls.jsonl", "summary.json", "final.md", "report.md", "recipe.yaml"):
            assert (run_dir / name).exists(), name
        assert len(yaml.safe_load((run_dir / "recipe.yaml").read_text())["angles"]) == 6
    finally:
        c.close()
    assert c.proc.returncode == 0


def test_stdio_protocol_errors(tmp_path, models_file):
    c = Client(["--runs-dir", str(tmp_path / "runs"), "--models", str(models_file)])
    try:
        c.proc.stdin.write(b"not json\n")
        c.proc.stdin.flush()
        assert json.loads(c.lines.get(timeout=20))["error"]["code"] == -32700
        assert c.request("no/such/method")["error"]["code"] == -32601
        assert c.request("tools/call", {"name": "nope"})["error"]["code"] == -32602
        assert c.request("ping")["result"] == {}  # still alive
    finally:
        c.close()


def test_bad_models_file_fails_at_startup(tmp_path, capsys):
    bad = tmp_path / "models.yaml"
    bad.write_text("models: [{name: x}]\n")
    assert main(["--runs-dir", str(tmp_path), "--models", str(bad)]) == 2
    assert "family" in capsys.readouterr().err


# ------------------------------------------------------------ in-process


def call(server, name, **args):
    resp = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                          "params": {"name": name, "arguments": args}})
    return resp["result"]


def wait(server, run_id):
    server.runs[run_id].thread.join(timeout=30)
    return call(server, "zerg_status", run_id=run_id)["structuredContent"]


def test_models_subset_and_given_angles(tmp_path, models_file):
    s = ZergServer(tmp_path / "runs", models_file)
    out = call(s, "zerg_start", task="t", angles=["a1", "a2"], models=["m-claude", "m-other"])["structuredContent"]
    st = wait(s, out["run_id"])
    assert st["status"] == "done" and "angles" not in st["stages_done"]
    d = tmp_path / "runs" / out["run_id"]
    calls = [json.loads(line) for line in (d / "calls.jsonl").read_text().splitlines()]
    assert {c["model"] for c in calls} == {"m-claude", "m-other"}
    # cluster/merge pointed at m-gpt, which is not in the run: falls back to the first model
    assert next(c for c in calls if c["stage"] == "cluster")["model"] == "m-claude"
    assert [c["stage"] for c in calls].count("spread") == 2 * 2


def test_tool_argument_errors(tmp_path, models_file):
    s = ZergServer(tmp_path / "runs", models_file)
    for args, needle in [
        ({}, "task is required"),
        ({"task": "t", "models": ["nope"]}, "unknown models"),
        ({"task": "t", "angles": "one"}, "angles"),
        ({"task": "t", "max_usd": -1}, "max_usd"),
        ({"task": "t", "recipe_path": "x.yaml"}, "recipe_path"),
        ({"recipe_path": str(tmp_path / "missing.yaml")}, "cannot load"),
    ]:
        res = call(s, "zerg_start", **args)
        assert res["isError"] and needle in res["content"][0]["text"], (args, res)
    for run_id in ("nope", "../x", ""):
        assert call(s, "zerg_status", run_id=run_id)["isError"]
    assert call(s, "zerg_result", run_id="nope")["isError"]
    assert not s.runs  # nothing started


def test_result_while_running_returns_status(tmp_path, models_file):
    s = ZergServer(tmp_path / "runs", models_file, provider=Router(fake=FakeProvider(delay=0.05)))
    run_id = call(s, "zerg_start", task="t", angles=["a"])["structuredContent"]["run_id"]
    res = call(s, "zerg_result", run_id=run_id)["structuredContent"]
    assert res["status"] == "running" and not res["done"] and "zerg_status" in res["next"]
    wait(s, run_id)
    assert "## Final answer" in call(s, "zerg_result", run_id=run_id)["content"][0]["text"]


def test_max_usd_and_recipe_path(tmp_path, models_file):
    s = ZergServer(tmp_path / "runs", models_file, dry_run=True)
    run_id = call(s, "zerg_start", recipe_path=str(ROOT / "examples" / "ideas.yaml"),
                  max_usd=0.0001)["structuredContent"]["run_id"]
    st = wait(s, run_id)
    assert st["status"] == "done" and st["stopped_by_budget"]
    text = call(s, "zerg_result", run_id=run_id)["content"][0]["text"]
    assert "Stopped by budget" in text
    assert (tmp_path / "runs" / run_id / "recipe.yaml").read_text() == (ROOT / "examples" / "ideas.yaml").read_text()


def test_list_survives_restart_and_marks_interrupted(tmp_path, models_file):
    s = ZergServer(tmp_path / "runs", models_file)
    run_id = call(s, "zerg_start", task="t", angles=["a"])["structuredContent"]["run_id"]
    wait(s, run_id)
    broken = tmp_path / "runs" / "20000101-000000-broken-0000"
    broken.mkdir()
    (broken / "calls.jsonl").write_text("")

    s2 = ZergServer(tmp_path / "runs", models_file)
    runs = call(s2, "zerg_list")["structuredContent"]["runs"]
    assert [(r["run_id"], r["status"]) for r in runs] == [(run_id, "done"), (broken.name, "interrupted")]
    assert runs[0]["task"] == "t"
    assert "## Final answer" in call(s2, "zerg_result", run_id=run_id)["content"][0]["text"]
    assert call(s2, "zerg_result", run_id=broken.name)["isError"]
    assert len(call(s2, "zerg_list", limit=1)["structuredContent"]["runs"]) == 1


def test_without_models_file_only_recipe_path(tmp_path):
    s = ZergServer(tmp_path / "runs", dry_run=True)
    assert "recipe_path" in s.tools["zerg_start"][0]["description"]
    assert call(s, "zerg_start", task="t")["isError"]


def test_notifications_get_no_response(tmp_path):
    s = ZergServer(tmp_path / "runs")
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}}) is None
    assert s.handle({"jsonrpc": "2.0", "method": "unknown/notification"}) is None
    assert s.handle({"id": 1, "method": "ping"})["error"]["code"] == -32600


def test_example_models_file_loads(tmp_path):
    s = ZergServer(tmp_path / "runs", ROOT / "examples" / "models.example.yaml", dry_run=True)
    assert len({m["family"] for m in s.models_file["models"]}) >= 3
    run_id = call(s, "zerg_start", task="t", angles=["a"], models=["gpt", "deepseek"])["structuredContent"]["run_id"]
    assert wait(s, run_id)["status"] == "done"
