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


class ColabUnavailableError(ColabExecutionError):
    """Raised when Colab refuses to allocate the accelerator (e.g. HTTP 503, ToS not accepted)."""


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
    """Colab GPU remote runner enforcing pre-flight budget check, session isolation, and teardown.

    Uses `google-colab-cli` (`colab run --gpu <accelerator> -s <session_name>`) natively on
    Windows PowerShell and Linux/macOS without WSL, and invokes `colab stop -s <session_name>`
    idempotently during `__exit__` so unrelated Colab sessions on the same account stay untouched.
    """

    def __init__(
        self,
        estimated_cost_usd: float,
        remaining_budget_usd: float,
        accelerator: str = "L4",
        session_name: str = "af-round",
        config_path: Path | str | None = None,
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
        if not session_name or not session_name.strip():
            raise ValueError("session_name must be a non-empty string for session isolation.")
        self.estimated_cost_usd = estimated_cost_usd
        self.remaining_budget_usd = remaining_budget_usd
        self.accelerator = accelerator
        self.session_name = session_name.strip()
        self.config_path = Path(config_path) if config_path is not None else None
        self.timeout_sec = timeout_sec
        self.dry_run = dry_run
        self._cmd_runner = cmd_runner or _default_cmd_runner
        self._colab_bin = colab_bin or shutil.which("colab") or "colab"

        self.connected: bool = False
        self.teardown_called: bool = False

    def _base_cmd(self) -> list[str]:
        cmd = [self._colab_bin]
        if self.config_path is not None:
            cmd.extend(["--config", str(self.config_path)])
        return cmd

    def __enter__(self) -> ColabRunner:
        if (
            not self.dry_run
            and shutil.which(self._colab_bin) is None
            and self._cmd_runner is _default_cmd_runner
        ):
            raise ColabExecutionError(
                "google-colab-cli ('colab') not found on PATH. "
                "Install via `uv tool install git+https://github.com/googlecolab/google-colab-cli.git` "
                "and verify auth with `colab --auth=oauth2 sessions`."
            )
        self.connected = True
        self.teardown_called = False
        return self

    @staticmethod
    def _build_remote_script(payload: dict[str, Any], custom_code: str | None = None) -> str:
        if custom_code is not None:
            return custom_code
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

    def run_single_round(
        self, payload: dict[str, Any], custom_code: str | None = None
    ) -> dict[str, Any]:
        """Execute a single bounded payload on an isolated remote Colab GPU session."""
        if not self.connected:
            raise RuntimeError("ColabRunner must be entered via `with ColabRunner(...)` first.")

        if self.dry_run:
            return {
                "status": "ok",
                "mode": "dry_run",
                "accelerator": self.accelerator,
                "session_name": self.session_name,
                "gpu": f"Simulated NVIDIA {self.accelerator}",
                "echo": payload,
            }

        with tempfile.TemporaryDirectory(prefix="auto_frontier_colab_") as tmp_dir:
            script_path = Path(tmp_dir) / "remote_round.py"
            script_path.write_text(
                self._build_remote_script(payload, custom_code=custom_code),
                encoding="ascii" if custom_code is None else "utf-8",
            )

            cmd = [
                *self._base_cmd(),
                "run",
                "--gpu",
                self.accelerator,
                "-s",
                self.session_name,
                str(script_path),
            ]
            proc = self._cmd_runner(cmd, self.timeout_sec)

        combined_output = f"{proc.stdout}\n{proc.stderr}".strip()
        if proc.returncode != 0:
            if "HTTP 503" in combined_output or "Terms of Servic" in combined_output:
                raise ColabUnavailableError(
                    f"Colab could not allocate {self.accelerator} for `{self.session_name}`:\n"
                    f"{combined_output[:800]}"
                )
            raise ColabExecutionError(
                f"`colab run --gpu {self.accelerator} -s {self.session_name}` "
                f"failed (exit {proc.returncode}):\n{combined_output[:800]}"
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
        """Idempotently stop only `self.session_name` to prevent orphaned billable runtimes."""
        if not self.connected:
            return
        try:
            if not self.dry_run:
                self._cmd_runner([*self._base_cmd(), "stop", "-s", self.session_name], 30)
        finally:
            self.connected = False
            self.teardown_called = True

    def list_active_sessions_raw(self) -> str:
        """Return raw `colab sessions` output to verify zero leftover runtimes after exit."""
        if self.dry_run:
            return "No active sessions (dry-run)."
        proc = self._cmd_runner([*self._base_cmd(), "sessions"], 30)
        return (proc.stdout or proc.stderr).strip()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.disconnect()
