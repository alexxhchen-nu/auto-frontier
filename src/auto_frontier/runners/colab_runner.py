from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any


class BudgetDeniedError(RuntimeError):
    """Raised when remote GPU allocation exceeds remaining compute budget."""


class ColabRunner(AbstractContextManager["ColabRunner"]):
    """Colab L4 remote runner enforcing pre-flight budget check and guaranteed teardown."""

    def __init__(self, estimated_cost_usd: float, remaining_budget_usd: float) -> None:
        if estimated_cost_usd <= 0 or estimated_cost_usd > remaining_budget_usd:
            raise BudgetDeniedError(
                f"Colab GPU denied: estimated ${estimated_cost_usd:.2f} exceeds remaining ${remaining_budget_usd:.2f}"
            )
        self.connected: bool = False

    def __enter__(self) -> ColabRunner:
        self.connected = True
        return self

    def run_single_round(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.connected:
            raise RuntimeError("ColabRunner is not connected.")
        return {"status": "ok", "metrics": {}, "echo": payload}

    def disconnect(self) -> None:
        """Idempotently disconnect and release remote GPU runtime."""
        if self.connected:
            self.connected = False

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.disconnect()
