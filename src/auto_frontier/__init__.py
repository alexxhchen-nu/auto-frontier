"""Auto-Frontier: Autonomous AI Scientific Research Framework."""

from auto_frontier.blind_verifier import BlindVerifier
from auto_frontier.contracts import (
    CandidatePatch,
    ProposerFn,
    StopReason,
    VerificationResult,
)
from auto_frontier.dual_memory import DualMemory
from auto_frontier.meta_harness import HarnessConfig, MetaHarness
from auto_frontier.search_controller import SearchController, SearchNode

__all__ = [
    "BlindVerifier",
    "CandidatePatch",
    "DualMemory",
    "HarnessConfig",
    "MetaHarness",
    "ProposerFn",
    "SearchController",
    "SearchNode",
    "StopReason",
    "VerificationResult",
]

__version__ = "0.1.0"
