"""Run a pre-registered benchmark (`spectral_denoise` or `step_recovery`) end-to-end through Auto-Frontier.

Modes:
  - `--mode dry-heuristic`: Offline deterministic proposer sequence (0 API cost, CI-safe)
  - `--mode param-search`: Offline UCB1-driven parametric mutation search (0 API cost)
  - `--mode gemini`: Live autonomous research loop powered by `GeminiProposer`
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from auto_frontier.blind_verifier import BlindVerifier
from auto_frontier.contracts import CandidatePatch
from auto_frontier.dual_memory import DualMemory
from auto_frontier.git_workspace import GitWorkspaceManager
from auto_frontier.meta_harness import HarnessConfig, MetaHarness
from auto_frontier.param_proposer import ParametricProposer
from auto_frontier.runners.colab_eval import (
    ColabRemoteEvaluator,
    ColabSessionEvaluator,
    local_sim_cmd_runner,
)
from auto_frontier.search_controller import SearchController


HEURISTIC_CANDIDATES: list[tuple[str, set[str], str]] = [
    (
        "Replace 3-point mean with 5-point moving average (still vulnerable to large impulse spikes).",
        {"moving_average", "window5", "linear_smooth"},
        """from __future__ import annotations

def denoise_signal(y: list[float]) -> list[float]:
    n = len(y)
    if n < 5:
        return list(y)
    out = [0.0] * n
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        out[i] = sum(y[lo:hi]) / (hi - lo)
    return out
""",
    ),
    (
        "Apply MAD-gated 5-point median spike despiking followed by 9-tap Savitzky-Golay cubic smoothing.",
        {"mad_despike", "median_filter", "savitzky_golay", "robust_smoothing"},
        """from __future__ import annotations

import statistics


def denoise_signal(y: list[float]) -> list[float]:
    n = len(y)
    if n == 0:
        return []
    if n < 9:
        return list(y)

    # Stage 1: Local median + MAD impulse rejection
    despiked = list(y)
    for i in range(n):
        lo = max(0, i - 3)
        hi = min(n, i + 4)
        win = y[lo:hi]
        med = statistics.median(win)
        mad = statistics.median([abs(v - med) for v in win]) + 1e-6
        if abs(y[i] - med) > 2.6 * 1.4826 * mad:
            despiked[i] = med

    # Stage 2: Reflect-padded 9-point Savitzky-Golay quadratic/cubic filter + light Binomial pass
    weights = [-21.0, 14.0, 39.0, 54.0, 59.0, 54.0, 39.0, 14.0, -21.0]
    norm = 231.0

    def _at(arr: list[float], idx: int) -> float:
        if idx < 0:
            return 2.0 * arr[0] - arr[-idx]
        if idx >= n:
            return 2.0 * arr[-1] - arr[2 * n - 2 - idx]
        return arr[idx]

    sg = [0.0] * n
    for i in range(n):
        acc = 0.0
        for k, w in enumerate(weights):
            acc += w * _at(despiked, i + k - 4)
        sg[i] = acc / norm

    # Stage 3: Light 5-tap Gaussian kernel [1, 4, 6, 4, 1] / 16 to suppress residual white noise
    k5 = [1.0, 4.0, 6.0, 4.0, 1.0]
    out = [0.0] * n
    for i in range(n):
        out[i] = sum(w * _at(sg, i + j - 2) for j, w in enumerate(k5)) / 16.0
    return out
""",
    ),
]


def _make_heuristic_proposer(ws_mgr: GitWorkspaceManager):
    idx = 0

    def _propose(context_window: list[dict[str, Any]], parent_node: str) -> CandidatePatch:
        nonlocal idx
        hyp, tags, src = HEURISTIC_CANDIDATES[min(idx, len(HEURISTIC_CANDIDATES) - 1)]
        idx += 1
        node_id = f"heur_{idx:03d}"
        diff = ws_mgr.register_candidate_source(src)
        return CandidatePatch(
            node_id=node_id,
            parent_id=parent_node,
            hypothesis=hyp,
            unified_diff=diff,
            embedding_or_tokens=set(tags),
            cost_usd=0.0,
        )

    return _propose


BENCHMARKS: dict[str, dict[str, float]] = {
    # Pre-registered per-benchmark generalization tolerance (see each protocol.md).
    "spectral_denoise": {"private_drop_tolerance": 0.05},
    "step_recovery": {"private_drop_tolerance": 0.08},
}


BACKEND_ALIASES = {"colab-session": "colab", "colab-session-sim": "colab-sim"}
EVAL_BACKENDS = ["local", "colab", "colab-sim", "colab-per-round", "colab-per-round-sim", *BACKEND_ALIASES]


def run_experiment(
    mode: str,
    max_rounds: int = 5,
    max_budget_usd: float = 0.50,
    target_score: float = 0.88,
    model: str = "gemini-3.1-flash-lite",
    output_dir: Path | None = None,
    seed: int = 0,
    eval_backend: str = "local",
    colab_gpu: str = "L4",
    colab_cost_per_round: float = 0.15,
    colab_budget: float = 2.00,
    benchmark: str = "spectral_denoise",
    strategy: str = "hybrid",
) -> dict[str, Any]:
    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    bench_src = REPO_ROOT / "benchmarks" / benchmark
    sys.modules.pop("evaluator", None)
    sys.path.insert(0, str(bench_src))
    from evaluator import evaluate_private, evaluate_public  # type: ignore

    work_root = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="af_bench_"))
    work_root.mkdir(parents=True, exist_ok=True)
    sandbox_ws = work_root / "workspace"
    if sandbox_ws.exists():
        shutil.rmtree(sandbox_ws)
    shutil.copytree(bench_src, sandbox_ws)
    (sandbox_ws / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["."]\ntestpaths = ["tests"]\n',
        encoding="utf-8",
    )

    subprocess.run(["git", "init", "-q"], cwd=sandbox_ws, check=False)
    subprocess.run(["git", "config", "user.email", "agent@auto-frontier.local"], cwd=sandbox_ws, check=False)
    subprocess.run(["git", "config", "user.name", "Auto-Frontier"], cwd=sandbox_ws, check=False)
    subprocess.run(["git", "add", "."], cwd=sandbox_ws, check=False)
    subprocess.run(["git", "commit", "-q", "-m", "chore: baseline solver"], cwd=sandbox_ws, check=False)

    baseline_pub = evaluate_public(sandbox_ws)
    baseline_priv = evaluate_private(sandbox_ws)

    ws_mgr = GitWorkspaceManager(sandbox_ws, "solver.py", enable_git_commits=True)
    remote_eval: ColabRemoteEvaluator | None = None
    pub_fn, priv_fn = evaluate_public, evaluate_private
    # `colab` = one reused runtime (default, recommended); `colab-per-round` = fresh VM per round.
    eval_backend = BACKEND_ALIASES.get(eval_backend, eval_backend)
    if eval_backend in ("colab-per-round", "colab-per-round-sim"):
        remote_eval = ColabRemoteEvaluator(
            benchmark_dir=bench_src,
            budget_usd=colab_budget,
            cost_per_round_usd=colab_cost_per_round,
            accelerator=colab_gpu,
            cmd_runner=local_sim_cmd_runner if eval_backend == "colab-per-round-sim" else None,
        )
        pub_fn, priv_fn = remote_eval.public_eval_fn, remote_eval.private_eval_fn
    elif eval_backend in ("colab", "colab-sim"):
        remote_eval = ColabSessionEvaluator(
            benchmark_dir=bench_src,
            budget_usd=colab_budget,
            cost_per_round_usd=colab_cost_per_round,
            accelerator=None if colab_gpu.lower() in ("none", "cpu") else colab_gpu,
            cmd_runner=local_sim_cmd_runner if eval_backend == "colab-sim" else None,
        )
        remote_eval.start()
        pub_fn, priv_fn = remote_eval.public_eval_fn, remote_eval.private_eval_fn
    elif eval_backend != "local":
        raise ValueError(f"Unsupported eval backend: {eval_backend}")

    verifier = BlindVerifier(
        workspace_dir=sandbox_ws,
        public_eval_fn=pub_fn,
        private_eval_fn=priv_fn,
        target_public_score=target_score,
        private_drop_tolerance=BENCHMARKS[benchmark]["private_drop_tolerance"],
    )
    memory = DualMemory(storage_dir=work_root / "traces", repo_dir=sandbox_ws, window_size=6)
    search = SearchController(exploration_c=1.414, novelty_max_similarity=0.80, max_rejection_retries=3)
    harness = MetaHarness(
        config=HarnessConfig(
            max_rounds=max_rounds,
            max_budget_usd=max_budget_usd,
            baseline_public_score=baseline_pub,
            non_regression_ratchet=True,
        ),
        search=search,
        verifier=verifier,
        memory=memory,
        apply_patch_fn=ws_mgr.apply_patch,
        rollback_fn=ws_mgr.rollback,
        commit_accepted_fn=ws_mgr.promote_accepted,
    )

    if mode == "dry-heuristic":
        proposer = _make_heuristic_proposer(ws_mgr)
    elif mode == "param-search":
        proposer = ParametricProposer(ws_mgr, seed=seed, strategy=strategy)
    elif mode == "gemini":
        from auto_frontier.proposer import GeminiProposer

        task_brief = (bench_src / "protocol.md").read_text(encoding="utf-8")
        proposer = GeminiProposer(workspace=ws_mgr, task_brief=task_brief, model=model)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    try:
        stop_reason = harness.run(proposer)
    finally:
        if isinstance(remote_eval, ColabSessionEvaluator):
            remote_eval.close()
    final_pub = evaluate_public(sandbox_ws)
    final_priv = evaluate_private(sandbox_ws)

    with contextlib.closing(sqlite3.connect(memory.sqlite_path)) as conn:
        rows = conn.execute(
            "SELECT round_idx, node_id, git_sha, public_score, regression_passed, cost_usd, hypothesis, feedback_summary "
            "FROM experiment_traces ORDER BY round_idx ASC"
        ).fetchall()

    trace_table = [
        {
            "round": r[0],
            "node_id": r[1],
            "git_sha": r[2],
            "public_score": round(r[3], 4),
            "regression_passed": bool(r[4]),
            "cost_usd": r[5],
            "hypothesis": r[6],
            "feedback": r[7],
        }
        for r in rows
    ]

    summary = {
        "benchmark": benchmark,
        "mode": mode,
        "model": model if mode == "gemini" else mode,
        "stop_reason": str(stop_reason),
        "rounds_executed": harness.rounds_completed,
        "baseline_public_score": round(baseline_pub, 4),
        "baseline_private_audit_score": round(baseline_priv, 4),
        "final_public_score": round(final_pub, 4),
        "final_private_audit_score": round(final_priv, 4),
        "public_private_gap": round(final_pub - final_priv, 4),
        "total_spent_usd": round(harness.spent_usd, 6),
        "eval_backend": eval_backend,
        "strategy": strategy if mode == "param-search" else None,
        "colab": None
        if remote_eval is None
        else {
            "gpu": colab_gpu,
            "remote_calls": remote_eval.remote_calls,
            "spent_usd": round(remote_eval.spent_usd, 4),
            "budget_usd": colab_budget,
            "last_gpu_seen": remote_eval.last_gpu,
            "retries_used": remote_eval.retries_used,
            "transient_errors": remote_eval.error_log,
        },
        "trace_jsonl": str(memory.jsonl_path),
        "trace_sqlite": str(memory.sqlite_path),
        "traces": trace_table,
    }
    (work_root / "summary_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an Auto-Frontier benchmark.")
    parser.add_argument("--benchmark", choices=sorted(BENCHMARKS), default="spectral_denoise")
    parser.add_argument("--mode", choices=["dry-heuristic", "param-search", "gemini"], default="dry-heuristic")
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--budget", type=float, default=0.50)
    parser.add_argument("--target-score", type=float, default=0.88)
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--strategy", choices=["hybrid", "ucb", "greedy", "random"], default="hybrid",
                        help="param-search parent policy (hybrid = 70%% incumbent hill-climb + 30%% UCB1).")
    parser.add_argument(
        "--eval-backend",
        choices=EVAL_BACKENDS,
        default="local",
        help="Per-round scoring: local CPU; colab = one reused Colab runtime (recommended, "
        "--colab-gpu none for CPU-only); colab-per-round = fresh VM every round; *-sim = local "
        "simulation. colab-session is an alias of colab.",
    )
    parser.add_argument("--colab-gpu", default="L4")
    parser.add_argument("--colab-cost-per-round", type=float, default=0.15)
    parser.add_argument("--colab-budget", type=float, default=2.00)
    args = parser.parse_args()

    report = run_experiment(
        mode=args.mode,
        max_rounds=args.max_rounds,
        max_budget_usd=args.budget,
        target_score=args.target_score,
        model=args.model,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        seed=args.seed,
        eval_backend=args.eval_backend,
        colab_gpu=args.colab_gpu,
        colab_cost_per_round=args.colab_cost_per_round,
        colab_budget=args.colab_budget,
        benchmark=args.benchmark,
        strategy=args.strategy,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
