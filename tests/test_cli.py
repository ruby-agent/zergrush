from pathlib import Path

from zergrush.cli import main

ROOT = Path(__file__).resolve().parent.parent


def test_run_and_report(tmp_path, capsys):
    assert main(["run", str(ROOT / "examples" / "ideas.yaml"), "--out", str(tmp_path), "--dry-run"]) == 0
    (run_dir,) = list(tmp_path.iterdir())
    for name in ("calls.jsonl", "pool.jsonl", "clusters.json", "scores.json", "final.md", "summary.json",
                 "report.md", "recipe.yaml"):
        assert (run_dir / name).exists(), name
    capsys.readouterr()
    assert main(["report", str(run_dir), "--top", "3"]) == 0
    out = capsys.readouterr().out
    assert "## Clusters" in out and "| 1 | **C1**" in out
    assert "## Models" in out and "claude-sonnet" in out
    assert "## Final answer" in out


def test_report_on_missing_dir(tmp_path, capsys):
    assert main(["report", str(tmp_path / "nope")]) == 2


def test_run_bad_recipe(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("task: x\n")
    assert main(["run", str(bad), "--out", str(tmp_path)]) == 2


def test_run_budget_override(tmp_path, capsys):
    assert main(["run", str(ROOT / "examples" / "ideas.yaml"), "--out", str(tmp_path), "--dry-run",
                 "--max-calls", "3"]) == 0
    assert "STOPPED" in capsys.readouterr().out
