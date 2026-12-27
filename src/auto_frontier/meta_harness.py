from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

from auto_frontier.blind_verifier import BlindVerifier
from auto_frontier.contracts import CandidatePatch, ProposerFn, StopReason
from auto_frontier.dual_memory import DualMemory
from auto_frontier.runners.colab_runner import (
    BudgetDeniedError,
    ColabExecutionError,
    ColabUnavailableError,
)
from auto_frontier.search_controller import SearchController


@dataclass(slots=True)
class HarnessConfig:
    max_rounds: int = 15
    max_budget_usd: float = 5.0
    baseline_public_score: float = 0.0
    non_regression_ratchet: bool = True


class MetaHarness:
    """Outer self-evolution loop enforcing GUARD non-regression ratchet and four stop rules."""

    def __init__(
        self,
        config: HarnessConfig,
        search: SearchController,
        verifier: BlindVerifier,
        memory: DualMemory,
        apply_patch_fn: Callable[[str], None],
        rollback_fn: Callable[[], None],
        commit_accepted_fn: Callable[[CandidatePatch, float], None] | None = None,
    ) -> None:
        self.config = config
        self.search = search
        self.verifier = verifier
        self.memory = memory
        self.apply_patch_fn = apply_patch_fn
        self.rollback_fn = rollback_fn
        self.commit_accepted_fn = commit_accepted_fn

        self.spent_usd: float = 0.0
        self.best_public_score: float = config.baseline_public_score
        self.best_node_id: str = "root"
        self.rounds_completed: int = 0
        self._last_diff_hash: str | None = None

    @staticmethod
    def _hash_diff(diff_text: str) -> str:
        return hashlib.sha256(diff_text.strip().encode("utf-8")).hexdigest()

    def check_pre_stop(self, round_idx: int, candidate_diff: str) -> StopReason:
        """Pre-execution guard: max rounds, budget ceiling, or consecutive identical diffs."""
        if round_idx >= self.config.max_rounds:
            return StopReason.MAX_ROUNDS_REACHED
        if self.spent_usd >= self.config.max_budget_usd:
            return StopReason.BUDGET_EXCEEDED

        curr_hash = self._hash_diff(candidate_diff)
        if self._last_diff_hash is not None and curr_hash == self._last_diff_hash:
            return StopReason.CONSECUTIVE_IDENTICAL_DIFFS
        self._last_diff_hash = curr_hash
        return StopReason.RUNNING

    def run(self, proposer: ProposerFn) -> StopReason:
        """Execute outer evolution loop; halt immediately when any stop condition triggers."""
        for round_idx in range(self.config.max_rounds + 1):
            if round_idx >= self.config.max_rounds:
                return StopReason.MAX_ROUNDS_REACHED
            if self.spent_usd >= self.config.max_budget_usd:
                return StopReason.BUDGET_EXCEEDED

            parent_id = self.search.select_node()
            patch: CandidatePatch = self.search.propose_with_novelty_gate(
                proposer, self.memory.get_working_context(), parent_id
            )

            stop = self.check_pre_stop(round_idx, patch.unified_diff)
            if stop != StopReason.RUNNING:
                return stop

            self.spent_usd += patch.cost_usd
            if self.spent_usd > self.config.max_budget_usd:
                return StopReason.BUDGET_EXCEEDED

            try:
                self.apply_patch_fn(patch.unified_diff)
            except Exception as exc:
                self.rollback_fn()
                self.search.update_reward(patch.node_id, 0.0)
                self.memory.record_turn(
                    round_idx=round_idx,
                    node_id=patch.node_id,
                    hypothesis=patch.hypothesis,
                    public_score=0.0,
                    regression_passed=False,
                    cost_usd=patch.cost_usd,
                    feedback_summary=f"Patch apply failed: {exc}",
                )
                self.rounds_completed = round_idx + 1
                continue

            try:
                result = self.verifier.verify()
            except BudgetDeniedError:
                self.rollback_fn()
                return StopReason.BUDGET_EXCEEDED
            except ColabUnavailableError:
                # Allocation refused: retrying every round would just fail the same way.
                self.rollback_fn()
                return StopReason.REMOTE_UNAVAILABLE
            except ColabExecutionError as exc:
                self.rollback_fn()
                self.search.update_reward(patch.node_id, 0.0)
                self.memory.record_turn(
                    round_idx=round_idx,
                    node_id=patch.node_id,
                    hypothesis=patch.hypothesis,
                    public_score=0.0,
                    regression_passed=False,
                    cost_usd=patch.cost_usd,
                    feedback_summary=f"Remote evaluation failed: {str(exc)[:300]}",
                )
                self.rounds_completed = round_idx + 1
                continue

            rejected_by_guard = "Rejected by blind generalization guard." in result.feedback_summary
            improved = (
                result.regression_passed
                and not rejected_by_guard
                and result.public_score > self.best_public_score
            )

            if not result.regression_passed or (self.config.non_regression_ratchet and not improved):
                self.rollback_fn()
                feedback = result.feedback_summary
                if result.regression_passed and not improved and not rejected_by_guard:
                    feedback += f" | GUARD ratchet rollback (best={self.best_public_score:.4f})."
            else:
                self.best_public_score = result.public_score
                self.best_node_id = patch.node_id
                feedback = result.feedback_summary + " | Promoted as new GUARD baseline."
                if self.commit_accepted_fn is not None:
                    self.commit_accepted_fn(patch, result.public_score)

            self.search.update_reward(patch.node_id, result.public_score)
            self.memory.record_turn(
                round_idx=round_idx,
                node_id=patch.node_id,
                hypothesis=patch.hypothesis,
                public_score=result.public_score,
                regression_passed=result.regression_passed,
                cost_usd=patch.cost_usd,
                feedback_summary=feedback,
            )
            self.rounds_completed = round_idx + 1

            if result.passed_target:
                return StopReason.VERIFIER_PASSED

        return StopReason.MAX_ROUNDS_REACHED
