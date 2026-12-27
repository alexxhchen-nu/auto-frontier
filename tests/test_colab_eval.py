from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from auto_frontier.runners.colab_eval import ColabRemoteEvaluator, local_sim_cmd_runner
from auto_frontier.runners.colab_runner import BudgetDeniedError

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "benchmarks/spectral_denoise"


def _run(*extra: str) -> dict:
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts/run_benchmark.py"), "--mode", "param-search",
         "--max-rounds", "30", "--target-score", "0.96", *extra],
        capture_output=True, text=True, check=True,
    )
    return json.loads(proc.stdout)


def test_remote_eval_matches_local_and_caches(tmp_path: Path) -> None:
    sys.path.insert(0, str(BENCH))
    from evaluator import evaluate_private, evaluate_public  # type: ignore

    ev = ColabRemoteEvaluator(BENCH, budget_usd=1.0, cost_per_round_usd=0.1,
                              cmd_runner=local_sim_cmd_runner)
    pub = ev.public_eval_fn(BENCH)
    priv = ev.private_eval_fn(BENCH)
    assert ev.remote_calls == 1  # public+private share one remote session
    assert abs(pub - evaluate_public(BENCH)) < 1e-12
    assert abs(priv - evaluate_private(BENCH)) < 1e-12
    assert ev.spent_usd == pytest.approx(0.1)


def test_remote_eval_denies_when_budget_exhausted(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ev = ColabRemoteEvaluator(BENCH, budget_usd=0.1, cost_per_round_usd=0.1,
                              cmd_runner=local_sim_cmd_runner)
    (ws / "solver.py").write_text((BENCH / "solver.py").read_text(encoding="utf-8"), encoding="utf-8")
    ev.public_eval_fn(ws)
    (ws / "solver.py").write_text("def denoise_signal(y):\n    return list(y)\n", encoding="utf-8")
    with pytest.raises(BudgetDeniedError):
        ev.public_eval_fn(ws)


def test_harness_with_colab_sim_backend_is_deterministic_and_matches_local() -> None:
    local = _run()
    sim = _run("--eval-backend", "colab-sim")
    assert [t["public_score"] for t in local["traces"]] == [t["public_score"] for t in sim["traces"]]
    assert sim["stop_reason"] == "verifier_passed"
    assert sim["colab"]["remote_calls"] == sim["rounds_executed"]


def test_harness_stops_on_colab_budget() -> None:
    rep = _run("--eval-backend", "colab-sim", "--colab-budget", "0.30", "--colab-cost-per-round", "0.15")
    assert rep["stop_reason"] == "budget_exceeded"
    assert rep["colab"]["spent_usd"] <= 0.30
