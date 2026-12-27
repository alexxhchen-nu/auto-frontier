from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from auto_frontier.runners.colab_runner import (
    RESULT_PREFIX,
    BudgetDeniedError,
    ColabExecutionError,
    ColabRunner,
)


def test_budget_denied_blocks_before_allocation() -> None:
    calls: list[list[str]] = []

    def fake_cmd(cmd: list[str], timeout_sec: int) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(BudgetDeniedError):
        ColabRunner(
            estimated_cost_usd=2.50,
            remaining_budget_usd=1.00,
            cmd_runner=fake_cmd,
        )
    assert calls == []


def test_single_round_l4_session_isolated_and_guaranteed_teardown() -> None:
    calls: list[list[str]] = []

    def fake_cmd(cmd: list[str], timeout_sec: int) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "run" in cmd:
            marker_payload = {
                "status": "ok",
                "gpu": "NVIDIA L4, 23034 MiB",
                "echo": {"round": 1},
            }
            return subprocess.CompletedProcess(
                cmd, 0, f"Provisioning...\n{RESULT_PREFIX}{json.dumps(marker_payload)}\n", ""
            )
        return subprocess.CompletedProcess(cmd, 0, "Stopped.", "")

    runner = ColabRunner(
        estimated_cost_usd=0.20,
        remaining_budget_usd=2.00,
        accelerator="L4",
        session_name="af-exp-01",
        config_path="/tmp/af_session.json",
        colab_bin="colab",
        cmd_runner=fake_cmd,
    )

    with runner as active:
        res = active.run_single_round({"round": 1})

    assert res["status"] == "ok"
    assert "NVIDIA L4" in res["gpu"]
    assert not runner.connected
    assert runner.teardown_called
    assert any(
        cmd[:8] == ["colab", "--config", str(Path("/tmp/af_session.json")), "run", "--gpu", "L4", "-s", "af-exp-01"]
        for cmd in calls
    )
    assert calls[-1] == ["colab", "--config", str(Path("/tmp/af_session.json")), "stop", "-s", "af-exp-01"]


def test_teardown_still_runs_isolated_stop_when_remote_round_fails() -> None:
    calls: list[list[str]] = []

    def failing_cmd(cmd: list[str], timeout_sec: int) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "run" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "Runtime quota error")
        return subprocess.CompletedProcess(cmd, 0, "Stopped.", "")

    runner = ColabRunner(
        estimated_cost_usd=0.10,
        remaining_budget_usd=1.00,
        session_name="af-fail-guard",
        colab_bin="colab",
        cmd_runner=failing_cmd,
    )

    with pytest.raises(ColabExecutionError):
        with runner as active:
            active.run_single_round({"round": 1})

    assert not runner.connected
    assert runner.teardown_called
    assert calls[-1] == ["colab", "stop", "-s", "af-fail-guard"]
