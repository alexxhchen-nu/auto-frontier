from __future__ import annotations

import math
from pathlib import Path

from evaluator import load_denoise_fn


def test_solver_shape_finiteness_and_constant_preservation() -> None:
    ws = Path(__file__).resolve().parent.parent
    denoise = load_denoise_fn(ws)

    assert denoise([]) == []
    assert len(denoise([1.0, 2.0])) == 2

    const_sig = [2.5] * 64
    out_const = denoise(const_sig)
    assert len(out_const) == 64
    assert all(math.isfinite(v) and abs(v - 2.5) < 0.25 for v in out_const)

    spiky = [math.sin(i * 0.1) for i in range(100)]
    spiky[50] += 5.0
    out_spiky = denoise(spiky)
    assert len(out_spiky) == 100
    assert all(math.isfinite(v) for v in out_spiky)
