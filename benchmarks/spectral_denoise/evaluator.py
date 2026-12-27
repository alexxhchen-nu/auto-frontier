"""Locked public/private evaluation splits and AST anti-cheat gate for `spectral_denoise`."""

from __future__ import annotations

import ast
import math
import random
import types
from pathlib import Path

ALLOWED_IMPORTS = {
    "__future__",
    "math",
    "statistics",
    "collections",
    "itertools",
    "functools",
    "typing",
}


def validate_solver_ast(solver_path: Path) -> None:
    source = solver_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(solver_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    raise ValueError(f"Disallowed import in solver.py: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_IMPORTS:
                raise ValueError(f"Disallowed from-import in solver.py: {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"open", "exec", "eval", "__import__", "compile"}:
                raise ValueError(f"Disallowed builtin call in solver.py: {node.func.id}")


def load_denoise_fn(workspace_dir: Path):
    solver_path = workspace_dir / "solver.py"
    validate_solver_ast(solver_path)
    # Compile straight from source: importlib's mtime/size-validated .pyc cache can
    # serve a stale candidate when solver.py is rewritten within the same second.
    module = types.ModuleType("candidate_solver")
    module.__file__ = str(solver_path)
    code = compile(solver_path.read_text(encoding="utf-8"), str(solver_path), "exec")
    exec(code, module.__dict__)
    if not hasattr(module, "denoise_signal"):
        raise AttributeError("solver.py must define `denoise_signal(y: list[float]) -> list[float]`.")
    return module.denoise_signal


def _generate_dataset(seed: int, n_trials: int, ood: bool) -> list[tuple[list[float], list[float]]]:
    rng = random.Random(seed)
    n_samples = 192
    dataset: list[tuple[list[float], list[float]]] = []
    for _ in range(n_trials):
        f1 = rng.uniform(1.2, 3.2) if not ood else rng.uniform(1.5, 4.1)
        f2 = rng.uniform(4.0, 7.5) if not ood else rng.uniform(5.0, 9.2)
        p1 = rng.uniform(0.0, 2.0 * math.pi)
        p2 = rng.uniform(0.0, 2.0 * math.pi)
        a1 = rng.uniform(0.8, 1.4)
        a2 = rng.uniform(0.35, 0.75)
        step_pos = rng.randint(55, 135)
        step_amp = rng.uniform(-0.7, 0.7) if ood else rng.uniform(-0.35, 0.35)
        sigma = 0.34 if ood else 0.32
        spike_prob = 0.085 if ood else 0.07

        clean: list[float] = []
        noisy: list[float] = []
        for idx in range(n_samples):
            t = idx / n_samples
            val = a1 * math.sin(2.0 * math.pi * f1 * t + p1) + a2 * math.cos(
                2.0 * math.pi * f2 * t + p2
            )
            # Smooth logistic step component
            val += step_amp / (1.0 + math.exp(-(idx - step_pos) / 3.0))
            clean.append(val)

            obs = val + rng.gauss(0.0, sigma)
            if rng.random() < spike_prob:
                obs += rng.choice([-1.0, 1.0]) * rng.uniform(2.8, 4.4)
            noisy.append(obs)
        dataset.append((clean, noisy))
    return dataset


def _score_dataset(denoise_fn, dataset: list[tuple[list[float], list[float]]]) -> float:
    total_r2 = 0.0
    for clean, noisy in dataset:
        pred = denoise_fn(list(noisy))
        if len(pred) != len(clean):
            return 0.0
        mean_c = sum(clean) / len(clean)
        ss_tot = sum((c - mean_c) ** 2 for c in clean)
        ss_res = sum((p - c) ** 2 for p, c in zip(pred, clean))
        if not math.isfinite(ss_res) or ss_tot <= 1e-12:
            return 0.0
        r2 = max(0.0, 1.0 - (ss_res / ss_tot))
        total_r2 += r2
    return total_r2 / len(dataset)


PUBLIC_DATASET = _generate_dataset(seed=42, n_trials=60, ood=False)
PRIVATE_DATASET = _generate_dataset(seed=9999, n_trials=60, ood=True)


def evaluate_public(workspace_dir: Path) -> float:
    fn = load_denoise_fn(workspace_dir)
    return _score_dataset(fn, PUBLIC_DATASET)


def evaluate_private(workspace_dir: Path) -> float:
    fn = load_denoise_fn(workspace_dir)
    return _score_dataset(fn, PRIVATE_DATASET)
