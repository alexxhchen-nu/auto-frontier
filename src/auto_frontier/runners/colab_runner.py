from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Callable

RESULT_PREFIX = "__AUTO_FRONTIER_RESULT__:"

CommandRunner = Callable[[list[str], int], subprocess.CompletedProcess[str]]


class BudgetDeniedError(RuntimeError):
    """Raised when remote GPU allocation exceeds remaining compute budget."""


class ColabExecutionError(RuntimeError):
    """Raised when the remote Colab execution or CLI invocation fails."""


def _default_cmd_runner(cmd: list[str], timeout_sec: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout_sec,
        check=False,
    )


class ColabRunner(AbstractContextManager["ColabRunner"]):
    """Colab GPU remote runner enforcing pre-flight budget check and guaranteed teardown.

    Uses `google-colab-cli` (`colab run --gpu <accelerator>`) on Windows/Linux without WSL,
    and invokes `colab stop` idempotently during `__exit__` so interrupted runs never leave
    orphaned billable runtimes behind.
    """

    def __init__(
        self,
        estimated_cost_usd: float,
        remaining_budget_usd: float,
        accelerator: str = "L4",
        timeout_sec: int = 600,
        colab_bin: str | None = None,
        dry_run: bool = False,
        cmd_runner: CommandRunner | None = None,
    ) -> None:
        if estimated_cost_usd <= 0 or estimated_cost_usd > remaining_budget_usd:
            raise BudgetDeniedError(
                f"Colab GPU denied: estimated ${estimated_cost_usd:.2f} "
                f"exceeds remaining ${remaining_budget_usd:.2f}"
            )
        self.estimated_cost_usd = estimated_cost_usd
        self.remaining_budget_usd = remaining_budget_usd
        self.accelerator = accelerator
        self.timeout_sec = timeout_sec
        self.dry_run = dry_run
        self._cmd_runner = cmd_runner or _default_cmd_runner
        self._colab_bin = colab_bin or shutil.which("colab") or "colab"

        self.connected: bool = False
        self.teardown_called: bool = False

    def __enter__(self) -> ColabRunner:
        if not self.dry_run and shutil.which(self._colab_bin) is None and self._cmd_runner is _default_cmd_runner:
            raise ColabExecutionError(
                "google-colab-cli ('colab') not found on PATH. "
                "Install via `uv tool install google-colab-cli` and run `colab auth login`."
            )
        self.connected = True
        self.teardown_called = False
        return self

    @staticmethod
    def _build_remote_script(payload: dict[str, Any]) -> str:
        payload_json = json.dumps(payload, ensure_ascii=False)
        return (
            "import json, platform, subprocess\n"
            f"payload = json.loads({payload_json!r})\n"
            "gpu_info = 'none'\n"
            "try:\n"
            "    out = subprocess.check_output(\n"
            "        ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],\n"
            "        text=True,\n"
            "    ).strip()\n"
            "    gpu_info = out or 'none'\n"
            "except Exception as exc:\n"
            "    gpu_info = f'unavailable ({exc})'\n"
            "result = {\n"
            "    'status': 'ok',\n"
            "    'gpu': gpu_info,\n"
            "    'python': platform.python_version(),\n"
            "    'platform': platform.platform(),\n"
            "    'echo': payload,\n"
            "}\n"
            f"print('{RESULT_PREFIX}' + json.dumps(result, ensure_ascii=False))\n"
        )

    def run_single_round(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute a single bounded payload on remote Colab GPU and parse structured JSON."""
        if not self.connected:
            raise RuntimeError("ColabRunner must be entered via `with ColabRunner(...)` first.")

        if self.dry_run:
            return {
                "status": "ok",
                "mode": "dry_run",
                "accelerator": self.accelerator,
                "gpu": f"Simulated NVIDIA {self.accelerator}",
                "echo": payload,
            }

        with tempfile.TemporaryDirectory(prefix="auto_frontier_colab_") as tmp_dir:
            script_path = Path(tmp_dir) / "remote_round.py"
            script_path.write_text(self._build_remote_script(payload), encoding="utf-8")

            cmd = [
                self._colab_bin,
                "run",
                "--gpu",
                self.accelerator,
                str(script_path),
            ]
            proc = self._cmd_runner(cmd, self.timeout_sec)

        combined_output = f"{proc.stdout}\n{proc.stderr}".strip()
        if proc.returncode != 0:
            raise ColabExecutionError(
                f"`colab run --gpu {self.accelerator}` failed (exit {proc.returncode}):\n"
                f"{combined_output[:800]}"
            )

        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(RESULT_PREFIX):
                raw_json = line[len(RESULT_PREFIX) :].strip()
                return json.loads(raw_json)

        raise ColabExecutionError(
            f"Colab run succeeded without structured result marker `{RESULT_PREFIX}`.\n"
            f"Output:\n{combined_output[:800]}"
        )

    def disconnect(self) -> None:
        """Idempotently stop/unassign any active Colab session to halt compute unit burn."""
        if not self.connected:
            return
        try:
            if not self.dry_run:
                # Belt-and-suspenders: even though `colab run` unassigns in its own finally block,
                # explicitly invoke `colab stop` in case an outer timeout/interrupt left a session open.
                self._cmd_runner([self._colab_bin, "stop"], 30)
        finally:
            self.connected = False
            self.teardown_called = True

    def list_active_sessions_raw(self) -> str:
        """Return raw `colab sessions` output to verify zero leftover runtimes after exit."""
        if self.dry_run:
            return "No active sessions (dry-run)."
        proc = self._cmd_runner([self._colab_bin, "sessions"], 30)
        return (proc.stdout or proc.stderr).strip()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.disconnect()
