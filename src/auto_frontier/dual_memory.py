from __future__ import annotations

import contextlib
import json
import sqlite3
import subprocess
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class DualMemory:
    """Dual-tier memory: fixed-window working context + Git/JSONL/SQLite trace ledger."""

    def __init__(
        self,
        storage_dir: Path,
        repo_dir: Path,
        window_size: int = 6,
    ) -> None:
        self.storage_dir = storage_dir.resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.repo_dir = repo_dir.resolve()

        self.working_window: deque[dict[str, Any]] = deque(maxlen=window_size)
        self.jsonl_path = self.storage_dir / "trace_events.jsonl"
        self.sqlite_path = self.storage_dir / "trace_ledger.sqlite3"
        self._init_sqlite()

    def _init_sqlite(self) -> None:
        with contextlib.closing(sqlite3.connect(self.sqlite_path)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiment_traces (
                    round_idx INTEGER PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    git_sha TEXT NOT NULL,
                    public_score REAL NOT NULL,
                    regression_passed INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    hypothesis TEXT NOT NULL,
                    feedback_summary TEXT NOT NULL
                )
                """
            )

    def current_git_sha(self) -> str:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=self.repo_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else "uncommitted"

    def record_turn(
        self,
        round_idx: int,
        node_id: str,
        hypothesis: str,
        public_score: float,
        regression_passed: bool,
        cost_usd: float,
        feedback_summary: str,
    ) -> None:
        """Persist turn simultaneously to working window, UTF-8 JSONL, and SQLite."""
        ts = datetime.now(timezone.utc).isoformat()
        sha = self.current_git_sha()

        entry = {
            "round": round_idx,
            "ts": ts,
            "node_id": node_id,
            "git_sha": sha,
            "public_score": public_score,
            "regression_passed": regression_passed,
            "cost_usd": cost_usd,
            "hypothesis": hypothesis,
            "feedback": feedback_summary,
        }
        self.working_window.append(entry)

        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        with contextlib.closing(sqlite3.connect(self.sqlite_path)) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiment_traces VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    round_idx,
                    ts,
                    node_id,
                    sha,
                    public_score,
                    int(regression_passed),
                    cost_usd,
                    hypothesis,
                    feedback_summary,
                ),
            )

    def get_working_context(self) -> list[dict[str, Any]]:
        return list(self.working_window)
