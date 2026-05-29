from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Setting1Config:
    """Sparse-beta setting with fixed ``m`` and ``d > m``."""

    m: int = 100
    d: int = 200
    s_star: int = 10
    N_list: Tuple[int, ...] = (400, 800, 1600, 3200, 6400, 12800, 25600, 51200)
    n_rep: int = 50


@dataclass(frozen=True)
class Setting2Config:
    """Dense-beta setting with ``m`` and ``n`` growing at a fixed ratio."""

    d: int = 2
    r_list: Tuple[int, ...] = (4, 8, 16, 32)
    N_list: Tuple[int, ...] = (400, 800, 1600, 3200, 6400, 12800, 25600, 51200)
    n_rep: int = 50


@dataclass(frozen=True)
class Setting4Config:
    """Dense-beta setting with fixed ``m`` and ``d < m`` (used for ablations)."""

    m: int = 50
    d: int = 2
    N_list: Tuple[int, ...] = (
        800,
        1600,
        3200,
        6400,
        12800,
        25600,
        51200,
        102400,
        204800,
    )
    n_rep: int = 50


@dataclass(frozen=True)
class Setting5Config:
    """Sparse-beta setting with low-rank environment means."""

    k: int = 60
    d: int = 100
    s_star: int = 10
    r_list: Tuple[int, ...] = (4, 8, 16, 32)
    N_list: Tuple[int, ...] = (400, 800, 1600, 3200, 6400, 12800, 25600, 51200)
    n_rep: int = 50


@dataclass(frozen=True)
class Setting6Config:
    """Sparse-beta setting with high-dimensional covariates (``d=1000``)."""

    d: int = 1000
    s_star: int = 5
    r_list: Tuple[int, ...] = (4, 8, 16, 32)
    N_list: Tuple[int, ...] = (400, 800, 1600, 4000)
    n_rep: int = 5
