from __future__ import annotations

import difflib
import subprocess
from pathlib import Path

from auto_frontier.contracts import CandidatePatch

FULL_FILE_PREFIX = "<<<UPDATED_SOURCE>>>\n"


def make_unified_diff(old_source: str, new_source: str, rel_path: str) -> str:
    """Generate a deterministic Git-style unified diff between two source strings."""
    old_lines = old_source.splitlines(keepends=True)
    new_lines = new_source.splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
    )


class GitWorkspaceManager:
    """Atomic single-target or unified-diff workspace manager with GUARD checkpoint rollback."""

    def __init__(
        self,
        workspace_dir: Path,
        target_rel_path: str,
        enable_git_commits: bool = False,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.target_rel_path = target_rel_path.replace("\\", "/")
        self.target_file = (self.workspace_dir / self.target_rel_path).resolve()
        if not self.target_file.exists():
            raise FileNotFoundError(f"Target file not found: {self.target_file}")
        self.enable_git_commits = enable_git_commits
        self._accepted_source: str = self.target_file.read_text(encoding="utf-8")
        self._staged_new_sources: dict[str, str] = {}

    @property
    def accepted_source(self) -> str:
        return self._accepted_source

    def register_candidate_source(self, new_source: str) -> str:
        """Compile `new_source` into a unified diff and cache exact source for zero-fuzz apply."""
        diff = make_unified_diff(self._accepted_source, new_source, self.target_rel_path)
        if not diff.strip():
            # Ensure non-empty diff hash while marking no-op
            diff = f"--- a/{self.target_rel_path}\n+++ b/{self.target_rel_path}\n"
        self._staged_new_sources[diff] = new_source
        return diff

    def apply_patch(self, patch_text: str) -> None:
        """Apply either a registered candidate diff, raw source payload, or standard git diff."""
        if patch_text in self._staged_new_sources:
            self.target_file.write_text(self._staged_new_sources[patch_text], encoding="utf-8")
            return

        if patch_text.startswith(FULL_FILE_PREFIX):
            new_src = patch_text[len(FULL_FILE_PREFIX) :]
            self.target_file.write_text(new_src, encoding="utf-8")
            return

        proc = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            input=patch_text,
            cwd=self.workspace_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git apply failed: {(proc.stderr or proc.stdout).strip()}")

    def rollback(self) -> None:
        """Restore target file cleanly to the last GUARD-accepted baseline."""
        self.target_file.write_text(self._accepted_source, encoding="utf-8")

    def promote_accepted(self, patch: CandidatePatch, new_score: float) -> None:
        """Lock current target file as the new GUARD baseline and optionally create a Git commit."""
        self._accepted_source = self.target_file.read_text(encoding="utf-8")
        if self.enable_git_commits and (self.workspace_dir / ".git").exists():
            subprocess.run(
                ["git", "add", self.target_rel_path],
                cwd=self.workspace_dir,
                capture_output=True,
                check=False,
            )
            subprocess.run(
                [
                    "git",
                    "commit",
                    "-m",
                    f"exp({patch.node_id}): score={new_score:.4f} - {patch.hypothesis[:64]}",
                ],
                cwd=self.workspace_dir,
                capture_output=True,
                check=False,
            )
