from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol


class StopReason(StrEnum):
    """Hard stop rules from the Agent Playbook."""

    RUNNING = "running"
    VERIFIER_PASSED = "verifier_passed"
    MAX_ROUNDS_REACHED = "max_rounds_reached"
    CONSECUTIVE_IDENTICAL_DIFFS = "identical_diffs"
    BUDGET_EXCEEDED = "budget_exceeded"
    REMOTE_UNAVAILABLE = "remote_unavailable"


@dataclass(slots=True)
class CandidatePatch:
    node_id: str
    parent_id: str | None
    hypothesis: str
    unified_diff: str
    embedding_or_tokens: set[str] = field(default_factory=set)
    cost_usd: float = 0.0


@dataclass(slots=True)
class VerificationResult:
    regression_passed: bool
    public_score: float
    passed_target: bool
    feedback_summary: str
    # Private split score is never exposed to SearchController or working memory.
    _private_audit_score: float | None = field(default=None, repr=False)


class ProposerFn(Protocol):
    def __call__(
        self, context_window: list[dict[str, Any]], parent_node: str
    ) -> CandidatePatch: ...
