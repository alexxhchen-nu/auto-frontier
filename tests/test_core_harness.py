from __future__ import annotations

import contextlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

from auto_frontier.blind_verifier import BlindVerifier
from auto_frontier.contracts import CandidatePatch, StopReason
from auto_frontier.dual_memory import DualMemory
from auto_frontier.git_workspace import GitWorkspaceManager
from auto_frontier.meta_harness import HarnessConfig, MetaHarness
from auto_frontier.proposer import GeminiProposer
from auto_frontier.search_controller import SearchController


def _init_mini_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "solver.py").write_text("VALUE = 1\n", encoding="utf-8")
    (ws / "test_mini.py").write_text(
        "from solver import VALUE\ndef test_ok():\n    assert isinstance(VALUE, int)\n",
        encoding="utf-8",
    )
    return ws


def test_search_controller_ucb1_and_novelty_rejection() -> None:
    sc = SearchController(exploration_c=1.414, novelty_max_similarity=0.80, max_rejection_retries=3)
    calls = 0

    def proposer(ctx: list[dict[str, Any]], parent_id: str) -> CandidatePatch:
        nonlocal calls
        calls += 1
        if calls == 1:
            return CandidatePatch("n1", parent_id, "h1", "diff1", {"alpha", "beta", "gamma"})
        if calls == 2:
            # Identical tokens -> rejected by Jaccard >= 0.80
            return CandidatePatch("n2_dup", parent_id, "h2_dup", "diff2", {"alpha", "beta", "gamma"})
        return CandidatePatch("n2_novel", parent_id, "h2_novel", "diff3", {"delta", "epsilon", "zeta"})

    p1 = sc.propose_with_novelty_gate(proposer, [], "root")
    sc.update_reward(p1.node_id, 0.75)
    p2 = sc.propose_with_novelty_gate(proposer, [], "root")
    assert p2.node_id == "n2_novel"
    assert calls == 3
    # Unvisited n2_novel must be selected next by UCB1 (infinite exploration bonus)
    assert sc.select_node() == "n2_novel"


def test_blind_verifier_blocks_private_overfitting(tmp_path: Path) -> None:
    ws = _init_mini_workspace(tmp_path)
    verifier = BlindVerifier(
        workspace_dir=ws,
        public_eval_fn=lambda _: 0.95,
        private_eval_fn=lambda _: 0.60,
        target_public_score=0.90,
        private_drop_tolerance=0.05,
    )
    res = verifier.verify()
    assert res.regression_passed
    assert res.public_score == 0.95
    assert not res.passed_target
    assert "Rejected by blind generalization guard." in res.feedback_summary
    assert "0.6" not in repr(res)


def test_dual_memory_window_eviction_and_sqlite_persistence(tmp_path: Path) -> None:
    ws = _init_mini_workspace(tmp_path)
    mem = DualMemory(storage_dir=tmp_path / "traces", repo_dir=ws, window_size=2)
    for idx in range(4):
        mem.record_turn(idx, f"n{idx}", f"hyp{idx}", 0.5 + idx * 0.1, True, 0.01, "ok")

    ctx = mem.get_working_context()
    assert len(ctx) == 2
    assert [c["round"] for c in ctx] == [2, 3]

    with contextlib.closing(sqlite3.connect(mem.sqlite_path)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM experiment_traces").fetchone()[0]
    assert count == 4


def test_meta_harness_guard_ratchet_and_stop_rules(tmp_path: Path) -> None:
    ws = _init_mini_workspace(tmp_path)
    ws_mgr = GitWorkspaceManager(ws, "solver.py")

    def eval_val(path: Path) -> float:
        ns: dict[str, Any] = {}
        exec((path / "solver.py").read_text(encoding="utf-8"), ns)
        return float(ns["VALUE"]) / 10.0

    verifier = BlindVerifier(ws, eval_val, eval_val, target_public_score=0.90)
    mem = DualMemory(tmp_path / "traces", ws)
    sc = SearchController()

    harness = MetaHarness(
        config=HarnessConfig(max_rounds=5, max_budget_usd=1.0, baseline_public_score=0.10),
        search=sc,
        verifier=verifier,
        memory=mem,
        apply_patch_fn=ws_mgr.apply_patch,
        rollback_fn=ws_mgr.rollback,
        commit_accepted_fn=ws_mgr.promote_accepted,
    )

    seq = [
        ("promote to 0.6", "VALUE = 6\n", {"v6"}),
        ("regress to 0.2 -> must rollback to 6", "VALUE = 2\n", {"v2"}),
        ("reach target 0.95 -> stop VERIFIER_PASSED", "VALUE = 10\n", {"v10"}),
    ]
    idx = 0

    def proposer(ctx: list[dict[str, Any]], parent: str) -> CandidatePatch:
        nonlocal idx
        hyp, code, tags = seq[idx]
        idx += 1
        diff = ws_mgr.register_candidate_source(code)
        return CandidatePatch(f"c{idx}", parent, hyp, diff, tags, cost_usd=0.05)

    reason = harness.run(proposer)
    assert reason == StopReason.VERIFIER_PASSED
    assert harness.rounds_completed == 3
    assert "VALUE = 10" in (ws / "solver.py").read_text(encoding="utf-8")

    # Verify round 1 (index 1) triggered GUARD ratchet rollback note
    events = [json.loads(line) for line in mem.jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert "GUARD ratchet rollback" in events[1]["feedback"]


def test_identical_diffs_and_budget_stop_rules(tmp_path: Path) -> None:
    ws = _init_mini_workspace(tmp_path)
    verifier = BlindVerifier(ws, lambda _: 0.3, lambda _: 0.3, target_public_score=0.95)
    mem = DualMemory(tmp_path / "t1", ws)
    sc = SearchController()
    harness = MetaHarness(
        HarnessConfig(max_rounds=5, max_budget_usd=1.0),
        sc,
        verifier,
        mem,
        apply_patch_fn=lambda _: None,
        rollback_fn=lambda: None,
    )
    reason = harness.run(lambda ctx, p: CandidatePatch("dup", p, "same", "SAME_DIFF", {"a"}, 0.1))
    assert reason == StopReason.CONSECUTIVE_IDENTICAL_DIFFS


def test_gemini_proposer_mocked_http_and_benchmark_dry_run(tmp_path: Path) -> None:
    ws = _init_mini_workspace(tmp_path)
    ws_mgr = GitWorkspaceManager(ws, "solver.py")

    def fake_http(url: str, body: dict[str, Any], headers: dict[str, str], timeout: int) -> dict[str, Any]:
        assert "x-goog-api-key" in headers
        payload = {
            "hypothesis": "Increase VALUE constant to 9",
            "strategy_tags": ["constant_boost", "linear", "step"],
            "updated_code": "VALUE = 9\n",
        }
        return {
            "candidates": [{"content": {"parts": [{"thought": True, "text": "internal reasoning..."}, {"text": json.dumps(payload)}]}}],
            "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 100},
        }

    proposer = GeminiProposer(
        workspace=ws_mgr,
        task_brief="Maximize VALUE",
        api_key="dummy-test-key-not-real",
        http_caller=fake_http,
    )
    patch = proposer([], "root")
    assert patch.hypothesis == "Increase VALUE constant to 9"
    assert "constant_boost" in patch.embedding_or_tokens
    assert "+VALUE = 9" in patch.unified_diff

    # Also run dry-heuristic benchmark CLI end-to-end
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts/run_benchmark.py"), "--mode", "dry-heuristic"],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(proc.stdout)
    assert report["stop_reason"] == "verifier_passed"
    assert report["final_public_score"] >= 0.88
    assert report["public_private_gap"] <= 0.05


def test_parametric_proposer_runs_real_search_without_api() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts/run_benchmark.py"), "--mode", "param-search",
         "--max-rounds", "30", "--target-score", "0.96", "--seed", "0"],
        capture_output=True, text=True, check=True,
    )
    report = json.loads(proc.stdout)
    assert report["stop_reason"] == "verifier_passed"
    assert report["rounds_executed"] > 1
    assert report["final_public_score"] >= 0.96
    assert report["public_private_gap"] <= 0.05
    assert report["total_spent_usd"] == 0.0


def test_expanded_param_space_breaks_sg_ceiling() -> None:
    """Fourier low-pass family lets the search pass 0.975 (old SG-only space plateaued at ~0.972)."""
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts/run_benchmark.py"), "--mode", "param-search",
         "--max-rounds", "60", "--target-score", "0.975", "--seed", "4"],
        capture_output=True, text=True, check=True,
    )
    report = json.loads(proc.stdout)
    assert report["stop_reason"] == "verifier_passed"
    assert report["final_public_score"] >= 0.975
    assert report["public_private_gap"] <= 0.05


def test_step_recovery_search_discovers_edge_preserving_filter() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts/run_benchmark.py"), "--benchmark", "step_recovery",
         "--mode", "param-search", "--max-rounds", "20", "--target-score", "0.94", "--seed", "3"],
        capture_output=True, text=True, check=True,
    )
    report = json.loads(proc.stdout)
    assert report["benchmark"] == "step_recovery"
    assert report["stop_reason"] == "verifier_passed"
    assert report["final_public_score"] >= 0.94
    assert report["public_private_gap"] <= 0.08


def test_strategy_options_behave_as_documented(tmp_path: Path) -> None:
    import pytest as _pytest

    from auto_frontier.param_proposer import DEFAULT_PARAMS, ParametricProposer, render_solver

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "solver.py").write_text(render_solver(DEFAULT_PARAMS), encoding="utf-8")
    mgr = GitWorkspaceManager(ws, "solver.py")
    with _pytest.raises(ValueError):
        ParametricProposer(mgr, strategy="nope")
    assert ParametricProposer(mgr, strategy="ucb").exploit_prob == 0.0
    assert ParametricProposer(mgr, strategy="greedy").exploit_prob == 1.0
    rnd = ParametricProposer(mgr, strategy="random", seed=1)
    a, b = rnd([], "root"), rnd([], "root")
    assert a.hypothesis.startswith("Random sample") and a.unified_diff != b.unified_diff