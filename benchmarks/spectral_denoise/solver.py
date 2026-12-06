"""Candidate signal recovery module evolved by Auto-Frontier.

Constraint: Pure Python stdlib math/statistics only. Must expose `denoise_signal(y: list[float]) -> list[float]`.
"""

from __future__ import annotations


def denoise_signal(y: list[float]) -> list[float]:
    """Baseline naive 3-point moving average (vulnerable to impulse spikes and edge lag)."""
    n = len(y)
    if n == 0:
        return []
    if n < 3:
        return list(y)
    out = [0.0] * n
    out[0] = (2.0 * y[0] + y[1]) / 3.0
    for i in range(1, n - 1):
        out[i] = (y[i - 1] + y[i] + y[i + 1]) / 3.0
    out[-1] = (y[-2] + 2.0 * y[-1]) / 3.0
    return out
