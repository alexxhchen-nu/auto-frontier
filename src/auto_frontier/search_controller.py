from __future__ import annotations

import math
from dataclasses import dataclass, field

from auto_frontier.contracts import CandidatePatch, ProposerFn


@dataclass
class SearchNode:
    node_id: str
    parent_id: str | None = None
    visits: int = 0
    total_reward: float = 0.0
    signature_tokens: set[str] = field(default_factory=set)

    @property
    def mean_reward(self) -> float:
        return self.total_reward / self.visits if self.visits > 0 else 0.0


class SearchController:
    """Budget-adaptive search controller: UCB1 + novelty rejection sampling."""

    def __init__(
        self,
        exploration_c: float = 1.414,
        novelty_max_similarity: float = 0.80,
        max_rejection_retries: int = 3,
    ) -> None:
        self.exploration_c = exploration_c
        self.novelty_max_similarity = novelty_max_similarity
        self.max_rejection_retries = max_rejection_retries
        self.nodes: dict[str, SearchNode] = {
            "root": SearchNode(node_id="root", visits=1)
        }
        self.total_selections: int = 1

    def select_node(self) -> str:
        """Select the next parent node to expand via UCB1."""

        def ucb1(node: SearchNode) -> float:
            if node.visits == 0:
                return float("inf")
            exploit = node.mean_reward
            explore = self.exploration_c * math.sqrt(
                math.log(self.total_selections) / node.visits
            )
            return exploit + explore

        best = max(self.nodes.values(), key=ucb1)
        return best.node_id

    def is_novel(self, candidate_tokens: set[str]) -> bool:
        """Compare Jaccard similarity against prior nodes to reject near-duplicates."""
        if not candidate_tokens:
            return True
        for node in self.nodes.values():
            if not node.signature_tokens:
                continue
            intersection = len(candidate_tokens & node.signature_tokens)
            union = len(candidate_tokens | node.signature_tokens)
            if union > 0 and (intersection / union) >= self.novelty_max_similarity:
                return False
        return True

    def propose_with_novelty_gate(
        self, proposer: ProposerFn, context_window: list[dict], parent_id: str
    ) -> CandidatePatch:
        """Sample candidate patches with novelty rejection gating."""
        last_patch: CandidatePatch | None = None
        for _ in range(self.max_rejection_retries):
            patch = proposer(context_window, parent_id)
            last_patch = patch
            tokens = patch.embedding_or_tokens or set(patch.unified_diff.split())
            if self.is_novel(tokens):
                self.nodes[patch.node_id] = SearchNode(
                    node_id=patch.node_id,
                    parent_id=parent_id,
                    signature_tokens=tokens,
                )
                return patch
        assert last_patch is not None
        if last_patch.node_id not in self.nodes:
            fallback_tokens = last_patch.embedding_or_tokens or set(
                last_patch.unified_diff.split()
            )
            self.nodes[last_patch.node_id] = SearchNode(
                node_id=last_patch.node_id,
                parent_id=parent_id,
                signature_tokens=fallback_tokens,
            )
        return last_patch

    def update_reward(self, node_id: str, reward: float) -> None:
        """Backpropagate evaluation reward along the ancestor chain."""
        self.total_selections += 1
        curr_id: str | None = node_id
        while curr_id is not None and curr_id in self.nodes:
            node = self.nodes[curr_id]
            node.visits += 1
            node.total_reward += reward
            curr_id = node.parent_id
