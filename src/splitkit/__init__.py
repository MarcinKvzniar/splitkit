"""splitkit: group-aware stratified dataset splitting without leakage."""

from __future__ import annotations

__version__ = "0.1.0"

from .api import evaluate, split
from .dataset import GroupedDataset
from .io import load_npz, save_npz
from .metrics import SplitMetrics, split_metrics
from .objectives import get_objective
from .problem import Budget, SplitProblem
from .result import SplitMapping, SplitResult
from .strategies import get_strategy, list_strategies
from .synthetic import from_preset, list_presets, make_synthetic

__all__ = [
    "Budget",
    "GroupedDataset",
    "SplitMapping",
    "SplitMetrics",
    "SplitProblem",
    "SplitResult",
    "__version__",
    "evaluate",
    "from_preset",
    "get_objective",
    "get_strategy",
    "list_presets",
    "list_strategies",
    "load_npz",
    "make_synthetic",
    "save_npz",
    "split",
    "split_metrics",
]
