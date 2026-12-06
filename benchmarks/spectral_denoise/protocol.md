# Pre-Registered Benchmark Protocol: `spectral_denoise` (GUARD v1)

## 1. Scientific Task Definition
Recover clean underlying multi-harmonic + transient step physiological signals $x[t]$ ($N = 192$ samples per trial) from corrupted observations $y[t] = x[t] + \epsilon_{\text{gauss}}[t] + \epsilon_{\text{impulse}}[t]$ containing heavy-tailed spike artifacts and high-frequency sensor noise, using **pure Python standard library only** (`math`, `statistics`, etc.).

## 2. Locked Evaluation Splits & Anti-Reward-Hacking Isolation
- **Public Split (`seed = 42`, `60` trials)**: Multi-harmonic waves with Gaussian noise ($\sigma = 0.32$) + 7% random impulse spikes ($\pm 3.5$). Exposed via `public_score` to `SearchController` and `DualMemory`.
- **Hidden Private Split (`seed = 9999`, `60` OOD trials)**: Shifted non-integer frequencies, sharp plateau/chirp transitions, Gaussian noise ($\sigma = 0.35$), and clustered burst spikes (9%). Never exposed to the proposer or working memory.
- **Metric**: Mean normalized $R^2 = \max\left(0, 1 - \frac{\sum_t (\hat{x}[t] - x[t])^2}{\sum_t (x[t] - \bar{x})^2}\right)$ across all 60 trials.

## 3. Hard Stop & GUARD Non-Regression Rules
1. `target_public_score = 0.88`
2. `private_drop_tolerance = 0.05` (`public_score - private_score <= 0.05` required to pass)
3. `max_rounds = 5`, `max_budget_usd = 0.50`
4. **AST Security & Anti-Cheat Gate**: `solver.py` may only import pure math/stdlib modules (`math`, `statistics`, `collections`, `itertools`, `functools`, `typing`, `__future__`); importing `os`, `sys`, `subprocess`, `random`, `pathlib`, or `evaluator` fails regression immediately.
