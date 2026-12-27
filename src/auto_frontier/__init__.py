"""Auto-Frontier: Autonomous AI Scientific Research Framework."""

from auto_frontier.blind_verifier import BlindVerifier
from auto_frontier.contracts import (
    CandidatePatch,
    ProposerFn,
    StopReason,
    VerificationResult,
)
from auto_frontier.dual_memory import DualMemory
from auto_frontier.git_workspace import GitWorkspaceManager, make_unified_diff
from auto_frontier.meta_harness import HarnessConfig, MetaHarness
from auto_frontier.param_proposer import ParametricProposer
from auto_frontier.proposer import GeminiProposer
from auto_frontier.runners.colab_runner import ColabRunner
from auto_frontier.search_controller import SearchController, SearchNode

__all__ = [
    "BlindVerifier",
    "CandidatePatch",
    "ColabRunner",
    "DualMemory",
    "GeminiProposer",
    "GitWorkspaceManager",
    "HarnessConfig",
    "MetaHarness",
    "ParametricProposer",
    "ProposerFn",
    "SearchController",
    "SearchNode",
    "StopReason",
    "VerificationResult",
    "make_unified_diff",
]

__version__ = "0.2.0"
