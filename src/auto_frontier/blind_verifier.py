from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Callable

from auto_frontier.contracts import VerificationResult

EvalFn = Callable[[Path], float]


class BlindVerifier:
    """External anti-reward-hacking verifier isolating public and private splits."""

    def __init__(
        self,
        workspace_dir: Path,
        public_eval_fn: EvalFn,
        private_eval_fn: EvalFn,
        target_public_score: float = 0.90,
        private_drop_tolerance: float = 0.05,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self._public_eval_fn = public_eval_fn
        self._private_eval_fn = private_eval_fn
        self.target_public_score = target_public_score
        self.private_drop_tolerance = private_drop_tolerance

    def run_regression_gate(self, timeout_sec: int = 120) -> tuple[bool, str]:
        """Cross-platform native pytest regression check (Windows & Linux safe)."""
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=short"],
            cwd=self.workspace_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_sec,
            check=False,
        )
        return proc.returncode == 0, (proc.stdout + proc.stderr).strip()

    def verify(self) -> VerificationResult:
        """Run unit regression gate followed by isolated public/private evaluation."""
        reg_ok, output = self.run_regression_gate()
        if not reg_ok:
            return VerificationResult(
                regression_passed=False,
                public_score=0.0,
                passed_target=False,
                feedback_summary=f"Unit regression failed:\n{output[:500]}",
            )

        pub_score = self._public_eval_fn(self.workspace_dir)
        priv_score = self._private_eval_fn(self.workspace_dir)

        generalizes = (pub_score - priv_score) <= self.private_drop_tolerance
        passed = (pub_score >= self.target_public_score) and generalizes

        summary = f"Regression OK | Public Score: {pub_score:.4f}"
        if pub_score >= self.target_public_score and not generalizes:
            summary += " | Rejected by blind generalization guard."

        return VerificationResult(
            regression_passed=True,
            public_score=pub_score,
            passed_target=passed,
            feedback_summary=summary,
            _private_audit_score=priv_score,
        )
