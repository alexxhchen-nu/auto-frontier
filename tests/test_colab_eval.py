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
    sim = _run("--eval-backend", "colab-per-round-sim")
    assert [t["public_score"] for t in local["traces"]] == [t["public_score"] for t in sim["traces"]]
    assert sim["stop_reason"] == "verifier_passed"
    assert sim["colab"]["remote_calls"] == sim["rounds_executed"]


def test_harness_stops_on_colab_budget() -> None:
    rep = _run("--eval-backend", "colab-per-round-sim", "--colab-budget", "0.30", "--colab-cost-per-round", "0.15")
    assert rep["stop_reason"] == "budget_exceeded"
    assert rep["colab"]["spent_usd"] <= 0.30


def test_allocation_refusal_is_free_and_stops_harness(tmp_path: Path) -> None:
    from auto_frontier.blind_verifier import BlindVerifier
    from auto_frontier.contracts import CandidatePatch, StopReason
    from auto_frontier.dual_memory import DualMemory
    from auto_frontier.meta_harness import HarnessConfig, MetaHarness
    from auto_frontier.search_controller import SearchController

    def refuse(cmd: list[str], timeout_sec: int) -> subprocess.CompletedProcess[str]:
        if "run" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "[colab] Backend returned HTTP 503 while allocating L4.")
        return subprocess.CompletedProcess(cmd, 0, "Stopped.", "")

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "solver.py").write_text((BENCH / "solver.py").read_text(encoding="utf-8"), encoding="utf-8")
    (ws / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    ev = ColabRemoteEvaluator(BENCH, budget_usd=1.0, cost_per_round_usd=0.15, cmd_runner=refuse)
    harness = MetaHarness(
        HarnessConfig(max_rounds=5, max_budget_usd=1.0),
        SearchController(),
        BlindVerifier(ws, ev.public_eval_fn, ev.private_eval_fn),
        DualMemory(tmp_path / "t", ws),
        apply_patch_fn=lambda _: None,
        rollback_fn=lambda: None,
    )
    seq = iter(range(100))
    reason = harness.run(lambda ctx, p: CandidatePatch(f"n{next(seq)}", p, "h", f"d{next(seq)}", {f"t{next(seq)}"}))
    assert reason == StopReason.REMOTE_UNAVAILABLE
    assert ev.remote_calls == 1
    assert ev.spent_usd == 0.0


def test_transient_failure_is_retried_and_logged() -> None:
    calls = {"run": 0}

    def flaky(cmd: list[str], timeout_sec: int) -> subprocess.CompletedProcess[str]:
        if "run" in cmd:
            calls["run"] += 1
            if calls["run"] == 1:
                return subprocess.CompletedProcess(cmd, 1, "", "[colab] websocket closed unexpectedly")
            return local_sim_cmd_runner(cmd, timeout_sec)
        return subprocess.CompletedProcess(cmd, 0, "Stopped.", "")

    sleeps: list[float] = []
    ev = ColabRemoteEvaluator(BENCH, budget_usd=1.0, cost_per_round_usd=0.1, cmd_runner=flaky,
                              sleep_fn=sleeps.append)
    assert ev.public_eval_fn(BENCH) > 0
    assert calls["run"] == 2 and ev.retries_used == 1 and sleeps == [5.0]
    assert "websocket closed" in ev.error_log[0]
    assert ev.spent_usd == pytest.approx(0.1)  # only the successful attempt is charged


def test_retries_exhausted_raises() -> None:
    from auto_frontier.runners.colab_runner import ColabExecutionError

    def always_fail(cmd: list[str], timeout_sec: int) -> subprocess.CompletedProcess[str]:
        if "run" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "[colab] kernel died")
        return subprocess.CompletedProcess(cmd, 0, "Stopped.", "")

    ev = ColabRemoteEvaluator(BENCH, budget_usd=1.0, cmd_runner=always_fail, max_retries=2,
                              sleep_fn=lambda _: None)
    with pytest.raises(ColabExecutionError):
        ev.public_eval_fn(BENCH)
    assert ev.remote_calls == 3 and len(ev.error_log) == 3 and ev.spent_usd == 0.0


def test_session_backend_reuses_one_runtime_and_always_stops() -> None:
    from auto_frontier.runners.colab_eval import ColabSessionEvaluator

    calls: list[list[str]] = []

    def rec(cmd: list[str], timeout_sec: int) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return local_sim_cmd_runner(cmd, timeout_sec)

    with ColabSessionEvaluator(BENCH, budget_usd=1.0, cost_per_round_usd=0.05, accelerator="T4",
                               cmd_runner=rec) as ev:
        pub = ev.public_eval_fn(BENCH)
        ev.private_eval_fn(BENCH)
    verbs = [c[1] for c in calls]
    assert verbs.count("new") == 1 and verbs.count("exec") == 1 and verbs[-1] == "stop"
    assert ["--gpu", "T4"] == calls[0][-2:]
    assert ev.closed and pub > 0 and ev.spent_usd == pytest.approx(0.05)


def test_session_backend_matches_local_end_to_end() -> None:
    local = _run()
    sess = _run("--eval-backend", "colab-sim", "--colab-gpu", "none")
    assert [t["public_score"] for t in local["traces"]] == [t["public_score"] for t in sess["traces"]]
    assert sess["stop_reason"] == "verifier_passed"


def test_default_colab_backend_is_session_and_stops_on_budget() -> None:
    rep = _run("--eval-backend", "colab-sim", "--colab-budget", "0.30", "--colab-cost-per-round", "0.15")
    assert rep["eval_backend"] == "colab-sim"
    assert rep["stop_reason"] == "budget_exceeded"
    assert rep["colab"]["spent_usd"] <= 0.30
