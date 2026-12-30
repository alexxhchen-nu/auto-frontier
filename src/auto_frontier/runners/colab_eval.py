"""Offload per-round benchmark evaluation to an isolated Colab GPU session.

Each harness round opens a fresh `ColabRunner` (budget pre-check -> run -> guaranteed
teardown), ships the locked evaluator + candidate solver as a self-contained script,
and returns public/private scores in ONE remote call. Scores are cached by solver hash
so `BlindVerifier`'s public and private eval callbacks share that single call.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from auto_frontier.runners.colab_runner import (
    RESULT_PREFIX,
    ColabExecutionError,
    ColabRunner,
    ColabUnavailableError,
    CommandRunner,
)


def local_sim_cmd_runner(cmd: list[str], timeout_sec: int) -> subprocess.CompletedProcess[str]:
    """Simulate `colab run/stop/sessions` by executing the script with the local Python.

    Lets the full remote-eval path (script build, marker parsing, teardown) be tested
    with zero GPU cost and no Colab auth.
    """
    if "run" in cmd or "exec" in cmd:
        script = cmd[cmd.index("-f") + 1] if "-f" in cmd else cmd[-1]
        return subprocess.run(
            [sys.executable, script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_sec,
            check=False,
        )
    return subprocess.CompletedProcess(cmd, 0, "Stopped.", "")


def build_remote_eval_script(evaluator_src: str, solver_src: str) -> str:
    return (
        "import json, pathlib, subprocess, sys, tempfile\n"
        "d = pathlib.Path(tempfile.mkdtemp(prefix='af_remote_'))\n"
        f"(d / 'evaluator.py').write_text({evaluator_src!r}, encoding='utf-8')\n"
        f"(d / 'solver.py').write_text({solver_src!r}, encoding='utf-8')\n"
        "ev = {'__name__': 'af_evaluator'}\n"
        "exec(compile((d / 'evaluator.py').read_text(encoding='utf-8'), str(d / 'evaluator.py'), 'exec'), ev)\n"
        "try:\n"
        "    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()\n"
        "except Exception:\n"
        "    gpu = 'none'\n"
        "res = {'status': 'ok', 'gpu': gpu,\n"
        "       'public': ev['evaluate_public'](d), 'private': ev['evaluate_private'](d)}\n"
        f"print({RESULT_PREFIX!r} + json.dumps(res))\n"
    )


class ColabRemoteEvaluator:
    """Budget-tracked remote evaluator producing `public_eval_fn` / `private_eval_fn`."""

    def __init__(
        self,
        benchmark_dir: Path,
        budget_usd: float,
        cost_per_round_usd: float = 0.15,
        accelerator: str = "L4",
        session_prefix: str = "af-eval",
        config_path: Path | str | None = None,
        cmd_runner: CommandRunner | None = None,
        runner_factory: Callable[..., ColabRunner] = ColabRunner,
        max_retries: int = 2,
        retry_backoff_sec: float = 5.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.evaluator_src = (Path(benchmark_dir) / "evaluator.py").read_text(encoding="utf-8")
        self.budget_usd = budget_usd
        self.cost_per_round_usd = cost_per_round_usd
        self.accelerator = accelerator
        self.session_prefix = session_prefix
        self.config_path = config_path
        self.cmd_runner = cmd_runner
        self.runner_factory = runner_factory
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        self.sleep_fn = sleep_fn
        self.retries_used = 0
        self.error_log: list[str] = []
        self.spent_usd = 0.0
        self.remote_calls = 0
        self.last_gpu: str | None = None
        self._cache: dict[str, tuple[float, float]] = {}

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.budget_usd - self.spent_usd)

    def _scores(self, workspace_dir: Path) -> tuple[float, float]:
        solver_src = (Path(workspace_dir) / "solver.py").read_text(encoding="utf-8")
        key = hashlib.sha256(solver_src.encode("utf-8")).hexdigest()
        if key in self._cache:
            return self._cache[key]

        script = build_remote_eval_script(self.evaluator_src, solver_src)
        res: dict[str, Any] | None = None
        for attempt in range(self.max_retries + 1):
            # Raises BudgetDeniedError before any allocation if the round is unaffordable.
            runner = self.runner_factory(
                estimated_cost_usd=self.cost_per_round_usd,
                remaining_budget_usd=self.remaining_usd,
                accelerator=self.accelerator,
                session_name=f"{self.session_prefix}-{self.remote_calls + 1:03d}",
                config_path=self.config_path,
                cmd_runner=self.cmd_runner,
            )
            self.remote_calls += 1
            try:
                with runner as active:
                    res = active.run_single_round({}, custom_code=script)
                break
            except ColabUnavailableError:
                raise  # allocation refusal: retrying will not help, let the harness stop
            except ColabExecutionError as exc:
                self.error_log.append(str(exc)[:600])
                if attempt >= self.max_retries:
                    raise
                self.retries_used += 1
                self.sleep_fn(self.retry_backoff_sec * (2**attempt))
        assert res is not None
        # Only charge rounds where a runtime actually executed (allocation refusals are free).
        self.spent_usd += self.cost_per_round_usd
        if res.get("status") != "ok" or "public" not in res:
            raise ColabExecutionError(f"Malformed remote eval result: {res}")
        self.last_gpu = res.get("gpu")
        scores = (float(res["public"]), float(res["private"]))
        self._cache[key] = scores
        return scores

    def public_eval_fn(self, workspace_dir: Path) -> float:
        return self._scores(workspace_dir)[0]

    def private_eval_fn(self, workspace_dir: Path) -> float:
        return self._scores(workspace_dir)[1]


class ColabSessionEvaluator(ColabRemoteEvaluator):
    """Reuse ONE Colab runtime for the whole experiment (`colab new` once, `colab exec` per round).

    Avoids a fresh VM allocation every round (slow, and the main source of transient
    failures). Budget is still checked before every round, and `close()` always stops the
    session. Use as a context manager. `accelerator=None` requests a CPU-only runtime.
    """

    def __init__(self, *args: Any, exec_timeout_sec: float = 300.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.exec_timeout_sec = exec_timeout_sec
        self.session_name = f"{self.session_prefix}-session"
        self.started = False
        self.closed = False
        from auto_frontier.runners.colab_runner import _default_cmd_runner

        self._run_cmd = self.cmd_runner or _default_cmd_runner
        import shutil

        self._colab_bin = shutil.which("colab") or "colab"

    def _base(self) -> list[str]:
        cmd = [self._colab_bin]
        if self.config_path is not None:
            cmd += ["--config", str(self.config_path)]
        return cmd

    def start(self) -> None:
        from auto_frontier.runners.colab_runner import BudgetDeniedError

        if self.cost_per_round_usd > self.remaining_usd:
            raise BudgetDeniedError("Budget cannot cover a single round; refusing to start a session.")
        cmd = [*self._base(), "new", "-s", self.session_name]
        if self.accelerator:
            cmd += ["--gpu", self.accelerator]
        proc = self._run_cmd(cmd, 600)
        out = f"{proc.stdout}\n{proc.stderr}".strip()
        if proc.returncode != 0:
            if "HTTP 503" in out or "Terms of Servic" in out or "precondition failed" in out:
                raise ColabUnavailableError(f"`colab new` refused for {self.accelerator or 'CPU'}:\n{out[:800]}")
            raise ColabExecutionError(f"`colab new` failed (exit {proc.returncode}):\n{out[:800]}")
        self.started = True

    def close(self) -> None:
        if self.started and not self.closed:
            try:
                self._run_cmd([*self._base(), "stop", "-s", self.session_name], 60)
            finally:
                self.closed = True

    def __enter__(self) -> "ColabSessionEvaluator":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _remote_once(self, script: str) -> dict[str, Any]:
        import json
        import tempfile

        from auto_frontier.runners.colab_runner import BudgetDeniedError

        if not self.started or self.closed:
            raise ColabExecutionError("Session is not running.")
        if self.cost_per_round_usd > self.remaining_usd:
            raise BudgetDeniedError(
                f"Round denied: ${self.cost_per_round_usd:.2f} exceeds remaining ${self.remaining_usd:.2f}"
            )
        with tempfile.TemporaryDirectory(prefix="af_exec_") as tmp:
            path = Path(tmp) / "round.py"
            path.write_text(script, encoding="utf-8")
            cmd = [*self._base(), "exec", "-s", self.session_name, "-f", str(path),
                   "--timeout", str(self.exec_timeout_sec)]
            proc = self._run_cmd(cmd, int(self.exec_timeout_sec) + 60)
        out = f"{proc.stdout}\n{proc.stderr}".strip()
        if proc.returncode != 0:
            raise ColabExecutionError(f"`colab exec` failed (exit {proc.returncode}):\n{out[:800]}")
        for line in reversed(proc.stdout.splitlines()):
            if RESULT_PREFIX in line:
                return json.loads(line.split(RESULT_PREFIX, 1)[1].strip())
        raise ColabExecutionError(f"`colab exec` returned no result marker:\n{out[:800]}")

    def _scores(self, workspace_dir: Path) -> tuple[float, float]:
        solver_src = (Path(workspace_dir) / "solver.py").read_text(encoding="utf-8")
        key = hashlib.sha256(solver_src.encode("utf-8")).hexdigest()
        if key in self._cache:
            return self._cache[key]
        script = build_remote_eval_script(self.evaluator_src, solver_src)
        res: dict[str, Any] | None = None
        for attempt in range(self.max_retries + 1):
            self.remote_calls += 1
            try:
                res = self._remote_once(script)
                break
            except ColabExecutionError as exc:
                self.error_log.append(str(exc)[:600])
                if attempt >= self.max_retries:
                    raise
                self.retries_used += 1
                self.sleep_fn(self.retry_backoff_sec * (2**attempt))
        assert res is not None
        self.spent_usd += self.cost_per_round_usd
        if res.get("status") != "ok" or "public" not in res:
            raise ColabExecutionError(f"Malformed remote eval result: {res}")
        self.last_gpu = res.get("gpu")
        scores = (float(res["public"]), float(res["private"]))
        self._cache[key] = scores
        return scores
