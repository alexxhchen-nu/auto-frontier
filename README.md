# Auto-Frontier

**Auto-Frontier** is a lightweight, pure-Python autonomous scientific research agent framework designed for native local Windows execution (zero WSL dependency) and on-demand remote Google Colab GPU offloading.

## Architecture Overview

Auto-Frontier decouples autonomous experimentation into four core modules:

1. **`SearchController`** (`src/auto_frontier/search_controller.py`): Budget-adaptive tree search combining **UCB1** exploration with **Jaccard novelty rejection sampling** to prevent local-optima stagnation.
2. **`BlindVerifier`** (`src/auto_frontier/blind_verifier.py`): Anti-reward-hacking gatekeeper that enforces unit regression checks (`pytest`) first and physically isolates public vs. private evaluation splits.
3. **`DualMemory`** (`src/auto_frontier/dual_memory.py`): Fixed-window working context (`deque`) paired with full-fidelity **Git SHA + UTF-8 JSONL + SQLite** experiment trace logging.
4. **`MetaHarness`** (`src/auto_frontier/meta_harness.py`): Outer self-evolution loop governed by four hard stop rules:
   - Verifier target passed (`verifier_passed`)
   - Maximum rounds reached (`max_rounds_reached`)
   - Consecutive identical diffs (`identical_diffs`)
   - Compute budget exceeded (`budget_exceeded`)

Remote compute offloading (`src/auto_frontier/runners/colab_runner.py`) validates remaining budget prior to allocation and guarantees immediate runtime disconnection on exit.

## Quickstart (Windows / Cross-Platform)

```powershell
git clone https://github.com/alexxhchen-nu/auto-frontier.git
cd auto-frontier
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
```

## License

Released under the [MIT License](LICENSE).
