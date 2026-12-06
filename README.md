# Auto-Frontier

**Auto-Frontier** (`v0.2.0`) is a lightweight, pure-Python autonomous scientific research agent framework designed for native local Windows execution (zero WSL dependency) and session-isolated remote Google Colab GPU offloading.

## Core Architecture

Auto-Frontier decouples autonomous scientific experimentation into six composable modules:

1. **`SearchController`** (`src/auto_frontier/search_controller.py`): Budget-adaptive tree search combining **UCB1** exploration with **Jaccard novelty rejection sampling** (`>= 0.80`) to prevent local-optima stagnation.
2. **`BlindVerifier`** (`src/auto_frontier/blind_verifier.py`): Anti-reward-hacking gatekeeper that enforces unit regression checks (`pytest`) and AST safety gates first, then physically isolates public vs. hidden out-of-distribution private splits.
3. **`DualMemory`** (`src/auto_frontier/dual_memory.py`): Fixed-window working context (`deque(maxlen=6)`) paired with full-fidelity **Git SHA + UTF-8 JSONL + SQLite** experiment trace logging.
4. **`MetaHarness`** (`src/auto_frontier/meta_harness.py`): Outer evolution loop governed by a **GUARD non-regression ratchet** (rolling back any candidate that fails to beat the current best score) and four hard stop rules (`verifier_passed`, `max_rounds_reached`, `identical_diffs`, `budget_exceeded`).
5. **`GeminiProposer` & `GitWorkspaceManager`** (`src/auto_frontier/proposer.py`, `src/auto_frontier/git_workspace.py`): Zero-dependency structured-JSON proposer (`gemini-3.1-flash-lite` default) paired with deterministic unified-diff compilation, atomic rollback, and per-promotion Git commits.
6. **`ColabRunner`** (`src/auto_frontier/runners/colab_runner.py`): Pre-flight budget guard + explicit `-s <session_name>` session isolation on `google-colab-cli` so ephemeral L4 GPU jobs tear down cleanly without disturbing other active Colab sessions.

## Quickstart (Windows PowerShell / Linux / macOS)

```powershell
git clone https://github.com/alexxhchen-nu/auto-frontier.git
cd auto-frontier
mise x -- python -m pip install -e ".[dev]"
mise x -- python -m pytest -v

# 1. Offline deterministic benchmark check (0 API cost)
mise x -- python scripts/run_benchmark.py --mode dry-heuristic

# 2. Live autonomous research loop (reads GEMINI_API_KEY or synced secrets.toml)
mise x -- python scripts/run_benchmark.py --mode gemini --max-rounds 5 --target-score 0.945

# 3. Isolated remote Colab L4 single-round runner verification
mise x -- python scripts/verify_colab_l4.py --live --gpu L4 --session-name af-gate4
```

## License

Released under the [MIT License](LICENSE).
