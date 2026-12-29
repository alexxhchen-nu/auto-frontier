# Pre-Registered Benchmark Protocol: `step_recovery` (GUARD v1)

## 1. Scientific Task Definition
Recover piecewise-constant signals with sharp level jumps plus slow sinusoidal drift ($N = 192$ samples per trial) from observations corrupted by Gaussian noise and impulse spikes, using **pure Python standard library only**. Unlike `spectral_denoise`, global low-pass methods (Fourier, wide Savitzky-Golay) blur or ring at the jumps, so the search must discover edge-preserving filters.

## 2. Locked Evaluation Splits & Anti-Reward-Hacking Isolation
- **Public Split (`seed = 42`, `60` trials)**: 3-6 jumps, levels in [-1.5, 1.5], drift amplitude 0.1-0.3, Gaussian noise ($\sigma = 0.25$), 6% impulse spikes ($\pm 2.5$-$4.0$).
- **Hidden Private Split (`seed = 9999`, `60` OOD trials)**: 5-9 jumps, drift amplitude 0.2-0.45, Gaussian noise ($\sigma = 0.30$), 9% impulse spikes. Never exposed to the proposer or working memory.
- **Metric**: Mean normalized $R^2$ across all 60 trials (same as `spectral_denoise`).

## 3. Hard Stop & GUARD Non-Regression Rules
1. `target_public_score = 0.94` (recommended)
2. `private_drop_tolerance = 0.08`. The private split is intrinsically harder (more jumps, more noise): even the naive baseline drops 0.097 and every filter family measured during protocol design drops 0.05-0.09, so the `spectral_denoise` tolerance of 0.05 would reject genuinely better solvers. 0.08 still rejects candidates that over-tune to the public split.
3. `max_rounds = 60`, offline `param-search` costs $0.
4. **AST Security & Anti-Cheat Gate**: identical to `spectral_denoise` (stdlib math-only imports; no `os`, `sys`, `subprocess`, `random`, `pathlib`, `evaluator`, `open`, `exec`, `eval`).
