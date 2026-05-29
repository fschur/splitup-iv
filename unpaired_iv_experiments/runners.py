from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from unpaired_iv.estimators import Estimator
from unpaired_iv.stats import mean_ci

from .cache import (
    cache_load,
    cache_save,
    cache_version,
    estimators_signature,
    jsonable,
)
from .dgp import DiscreteEnvDGP


# ---------------------------------------------------------------------------
# Warning capture / deduplication.
#
# Estimator fits frequently trip ``RuntimeWarning: divide by zero / overflow /
# invalid value encountered in matmul`` from the underlying BLAS on
# near-singular Gram matrices (those are already handled downstream by the
# explicit ridge and PSD projections). Emitting them once per offending matmul
# per worker per rep produces thousands of duplicate lines. We instead:
#   1. capture every warning inside each worker into a structured payload,
#   2. return that payload alongside the rep result,
#   3. dedupe across the whole grid in the parent process,
#   4. emit each unique (filename, lineno, category, message) exactly once at
#      the end of the grid.
# ---------------------------------------------------------------------------


WarningRecord = Tuple[str, int, str, str]  # (filename, lineno, category, message)


def _records_from_caught(caught) -> List[WarningRecord]:
    """Convert a ``warnings.catch_warnings(record=True)`` list to a deduped payload."""
    seen: set[WarningRecord] = set()
    out: List[WarningRecord] = []
    for w in caught:
        key: WarningRecord = (
            str(w.filename),
            int(w.lineno),
            str(getattr(w.category, "__name__", "Warning")),
            str(w.message),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


_WARNING_CATEGORIES: Dict[str, type] = {
    "Warning": Warning,
    "RuntimeWarning": RuntimeWarning,
    "UserWarning": UserWarning,
    "DeprecationWarning": DeprecationWarning,
    "FutureWarning": FutureWarning,
    "PendingDeprecationWarning": PendingDeprecationWarning,
}


def _emit_unique_warnings(records: List[WarningRecord]) -> None:
    """Emit each unique captured warning record once via ``warnings.warn_explicit``."""
    if not records:
        return
    seen: set[WarningRecord] = set()
    for rec in records:
        if rec in seen:
            continue
        seen.add(rec)
        filename, lineno, cat_name, message = rec
        category = _WARNING_CATEGORIES.get(cat_name, RuntimeWarning)
        warnings.warn_explicit(message, category, filename, lineno)


def _single_rep(dgp, estimators, m, r_y, r_x, beta_fn, seed, store_set):
    """Execute one Monte-Carlo replication (worker for joblib).

    All numerical work is wrapped in ``warnings.catch_warnings(record=True)``
    so that benign BLAS-level floating-point-flag cascades (near-singular Gram
    matrices that already have explicit ridge or PSD projection downstream) do
    not flood the console. The deduped set of captured warning records is
    returned to the parent process, which emits each unique one exactly once
    after the whole grid completes.
    """
    local = np.random.default_rng(seed)

    errs: Dict[str, float] = {}
    extras: Dict[str, Any] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        beta = beta_fn(local)
        data = dgp.sample_unpaired(m=m, r_y=r_y, r_x=r_x, beta=beta, rng=local)
        for k, est in estimators.items():
            bhat = est.fit(data, rng=local)
            errs[k] = float(np.sum(np.abs(bhat - beta)))
            if store_set and k in store_set:
                extras[k] = (beta.tolist(), np.asarray(bhat).tolist())

    return seed, errs, extras, _records_from_caught(caught)


def run_grid_fixed_m_by_N(
    dgp: DiscreteEnvDGP,
    estimators: Dict[str, Estimator],
    m_fixed: int,
    N_list: List[int],
    beta_fn: Callable[[np.random.Generator], np.ndarray],
    n_rep: int,
    rng_seed: int = 0,
    r_x_mult: float = 1.0,
    r_y_mult: float = 1.0,
    *,
    use_cache: bool = False,
    cache_dir: str = "results_current/cache",
    cache_tag: str = "",
    n_jobs: int = 1,
) -> Dict[str, List[Dict[str, float]]]:
    """Run experiments with fixed m and increasing total N."""
    if use_cache:
        payload = {
            "version": cache_version(),
            "cache_tag": str(cache_tag),
            "dgp": jsonable(getattr(dgp, "cfg", None)),
            "estimators": estimators_signature(estimators),
            "m_fixed": int(m_fixed),
            "N_list": list(map(int, N_list)),
            "n_rep": int(n_rep),
            "rng_seed": int(rng_seed),
            "r_x_mult": float(r_x_mult),
            "r_y_mult": float(r_y_mult),
            "beta_fn": jsonable(beta_fn),
        }
        cached = cache_load(cache_dir, "run_grid_fixed_m_by_N", payload)
        if cached is not None:
            return cached

    rng = np.random.default_rng(rng_seed)
    results: Dict[str, List[Dict[str, float]]] = {k: [] for k in estimators.keys()}
    all_warning_records: List[WarningRecord] = []

    total_steps = len(N_list)
    pbar = tqdm(total=total_steps, desc="run_grid_fixed_m_by_N")

    denom = r_x_mult + r_y_mult
    if denom <= 0:
        raise ValueError("Need r_x_mult + r_y_mult > 0.")

    for N in N_list:
        r_base = int(N // max(int(m_fixed * denom), 1))
        r_y = int(np.floor(r_y_mult * r_base))
        r_x = int(np.floor(r_x_mult * r_base))

        if m_fixed < 2 or r_y < 1 or r_x < 1:
            for k in estimators.keys():
                results[k].append(
                    {
                        "N": float("nan"),
                        "m": m_fixed,
                        "r_y": r_y,
                        "r_x": r_x,
                        "mean": np.nan,
                        "lower": np.nan,
                        "upper": np.nan,
                        "median": np.nan,
                    }
                )
            pbar.update(1)
            continue

        N_eff = m_fixed * (r_y + r_x)

        # Pre-generate seeds for reproducibility
        seeds = [int(rng.integers(1_000_000_000)) for _ in range(n_rep)]

        # Run n_rep repetitions in parallel
        batch = Parallel(n_jobs=n_jobs)(
            delayed(_single_rep)(dgp, estimators, m_fixed, r_y, r_x, beta_fn, s, None)
            for s in seeds
        )

        errs: Dict[str, List[float]] = {k: [] for k in estimators.keys()}
        for _seed, err_dict, _extras, warn_recs in batch:
            for k in estimators.keys():
                errs[k].append(err_dict[k])
            all_warning_records.extend(warn_recs)

        for k in estimators.keys():
            mu, lo, up, med = mean_ci(errs[k])
            rec: Dict[str, Any] = {
                "N": float(N_eff),
                "m": float(m_fixed),
                "r_y": float(r_y),
                "r_x": float(r_x),
                "mean": float(mu),
                "lower": float(lo),
                "upper": float(up),
                "median": float(med),
            }
            results[k].append(rec)

        pbar.update(1)

    pbar.close()
    _emit_unique_warnings(all_warning_records)
    if use_cache:
        cache_save(cache_dir, "run_grid_fixed_m_by_N", payload, results)
    return results


def run_grid_by_rN(
    dgp: DiscreteEnvDGP,
    estimators: Dict[str, Estimator],
    r_list: List[int],
    N_list: List[int],
    beta_fn: Callable[[np.random.Generator], np.ndarray],
    n_rep: int,
    rng_seed: int = 0,
    *,
    use_cache: bool = True,
    cache_dir: str = "results_current/cache",
    cache_tag: str = "",
    return_rep_errs: bool = False,
    store_estimates_for: Optional[List[str]] = None,
    n_jobs: int = 1,
) -> Dict[int, Dict[str, List[Dict[str, Any]]]]:
    """Run experiments varying r and total N."""
    if store_estimates_for is not None:
        store_set = set(store_estimates_for)
    else:
        store_set = set()
    want_store_estimates = bool(store_set)
    want_rep_errs = bool(return_rep_errs)

    if use_cache:
        payload = {
            "version": cache_version(),
            "cache_tag": str(cache_tag),
            "dgp": jsonable(getattr(dgp, "cfg", None)),
            "estimators": estimators_signature(estimators),
            "r_list": list(map(int, r_list)),
            "N_list": list(map(int, N_list)),
            "n_rep": int(n_rep),
            "rng_seed": int(rng_seed),
            "beta_fn": jsonable(beta_fn),
            "return_rep_errs": bool(return_rep_errs),
            "store_estimates_for": sorted(list(store_set)),
        }
        cached = cache_load(cache_dir, "run_grid_by_rN", payload)
        if cached is not None:
            return cached

    rng = np.random.default_rng(rng_seed)
    results: Dict[int, Dict[str, List[Dict[str, Any]]]] = {
        int(r): {k: [] for k in estimators.keys()} for r in r_list
    }
    all_warning_records: List[WarningRecord] = []

    total_steps = len(r_list) * len(N_list)
    pbar = tqdm(total=total_steps, desc="run_grid_by_rN")

    for r in r_list:
        r = int(r)
        for N in N_list:
            N = int(N)
            m = int(N // (2 * r))

            if m < 2:
                for k in estimators.keys():
                    rec: Dict[str, Any] = {
                        "N": float(N),
                        "m": float(m),
                        "mean": np.nan,
                        "lower": np.nan,
                        "upper": np.nan,
                        "median": np.nan,
                    }
                    if want_rep_errs:
                        rec["rep_errs"] = [float("nan")] * int(n_rep)
                    if want_store_estimates and k in store_set:
                        rec["rep_beta"] = []
                        rec["rep_bhat"] = []
                        rec["rep_seeds"] = []
                    results[int(r)][k].append(rec)
                pbar.update(1)
                continue

            # Pre-generate seeds for reproducibility
            seeds = [int(rng.integers(1_000_000_000)) for _ in range(n_rep)]

            # Run n_rep repetitions in parallel
            batch = Parallel(n_jobs=n_jobs)(
                delayed(_single_rep)(
                    dgp,
                    estimators,
                    m,
                    r,
                    r,
                    beta_fn,
                    s,
                    store_set if want_store_estimates else None,
                )
                for s in seeds
            )

            errs: Dict[str, List[float]] = {k: [] for k in estimators.keys()}
            if want_rep_errs:
                rep_errs: Dict[str, List[float]] = {k: [] for k in estimators.keys()}
            if want_store_estimates:
                rep_beta: Dict[str, List[List[float]]] = {
                    k: [] for k in estimators.keys()
                }
                rep_bhat: Dict[str, List[List[float]]] = {
                    k: [] for k in estimators.keys()
                }
                rep_seeds: List[int] = []
            for seed, err_dict, extra_dict, warn_recs in batch:
                if want_store_estimates:
                    rep_seeds.append(seed)
                for k in estimators.keys():
                    err = err_dict[k]
                    errs[k].append(err)
                    if want_rep_errs:
                        rep_errs[k].append(err)
                    if want_store_estimates and k in store_set and k in extra_dict:
                        rep_beta[k].append(extra_dict[k][0])
                        rep_bhat[k].append(extra_dict[k][1])
                all_warning_records.extend(warn_recs)

            for k in estimators.keys():
                mu, lo, up, med = mean_ci(errs[k])
                rec = {
                    "N": float(N),
                    "m": float(m),
                    "mean": float(mu),
                    "lower": float(lo),
                    "upper": float(up),
                    "median": float(med),
                }
                if want_rep_errs:
                    rec["rep_errs"] = rep_errs[k]
                if want_store_estimates and k in store_set:
                    rec["rep_beta"] = rep_beta[k]
                    rec["rep_bhat"] = rep_bhat[k]
                    rec["rep_seeds"] = rep_seeds
                results[int(r)][k].append(rec)

            pbar.update(1)

    pbar.close()
    _emit_unique_warnings(all_warning_records)
    if use_cache:
        cache_save(cache_dir, "run_grid_by_rN", payload, results)
    return results


def run_heatmap_by_m_tau(
    dgp: DiscreteEnvDGP,
    estimators: Dict[str, Estimator],
    m_list: List[int],
    tau_list: List[int],
    beta_fn: Callable[[np.random.Generator], np.ndarray],
    n_rep: int,
    rng_seed: int = 0,
    *,
    use_cache: bool = True,
    cache_dir: str = "results_current/cache",
    cache_tag: str = "",
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Run heatmap experiments over m and tau.

    Returns a tuple ``(mean_mats, median_mats)`` of dicts keyed by estimator
    name, each holding a ``(len(tau_list), len(m_list))`` matrix of summary
    errors aggregated across the ``n_rep`` repetitions.
    """
    if use_cache:
        payload = {
            "version": cache_version(),
            "cache_tag": str(cache_tag),
            "dgp": jsonable(getattr(dgp, "cfg", None)),
            "estimators": estimators_signature(estimators),
            "m_list": list(map(int, m_list)),
            "tau_list": list(map(int, tau_list)),
            "n_rep": int(n_rep),
            "rng_seed": int(rng_seed),
            "beta_fn": jsonable(beta_fn),
            "output": "mean_median",
        }
        cached = cache_load(cache_dir, "run_heatmap_by_m_tau", payload)
        if cached is not None:
            return cached

    rng = np.random.default_rng(rng_seed)

    mean_mats = {k: np.zeros((len(tau_list), len(m_list))) for k in estimators.keys()}
    median_mats = {k: np.zeros((len(tau_list), len(m_list))) for k in estimators.keys()}
    total_steps = len(m_list) * len(tau_list) * n_rep
    pbar = tqdm(total=total_steps, desc="run_heatmap_by_m_tau")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for i, m in enumerate(m_list):
            m = int(m)
            for j, tau in enumerate(tau_list):
                tau = int(tau)
                errs: Dict[str, List[float]] = {k: [] for k in estimators.keys()}

                for _ in range(n_rep):
                    local = np.random.default_rng(rng.integers(1_000_000_000))
                    beta = beta_fn(local)
                    data = dgp.sample_unpaired(
                        m=m, r_y=tau, r_x=tau, beta=beta, rng=local
                    )

                    for k, est in estimators.items():
                        bhat = est.fit(data, rng=local)
                        errs[k].append(float(np.sum(np.abs(bhat - beta))))
                    pbar.update(1)

                for k in estimators.keys():
                    mean_mats[k][j, i] = np.mean(errs[k])
                    median_mats[k][j, i] = np.median(errs[k])

    pbar.close()
    _emit_unique_warnings(_records_from_caught(caught))
    result = (mean_mats, median_mats)
    if use_cache:
        cache_save(cache_dir, "run_heatmap_by_m_tau", payload, result)
    return result


def run_heatmap_by_N_tau(
    dgp: DiscreteEnvDGP,
    estimators: Dict[str, Estimator],
    N_list: List[int],
    tau_list: List[int],
    beta_fn: Callable[[np.random.Generator], np.ndarray],
    n_rep: int,
    rng_seed: int = 0,
    *,
    use_cache: bool = True,
    cache_dir: str = "results_current/cache",
    cache_tag: str = "",
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Run heatmap experiments over N and tau.

    Returns a tuple ``(mean_mats, median_mats)`` of dicts keyed by estimator
    name, each holding a ``(len(tau_list), len(N_list))`` matrix of summary
    errors aggregated across the ``n_rep`` repetitions.
    """
    if use_cache:
        payload = {
            "version": cache_version(),
            "cache_tag": str(cache_tag),
            "dgp": jsonable(getattr(dgp, "cfg", None)),
            "estimators": estimators_signature(estimators),
            "N_list": list(map(int, N_list)),
            "tau_list": list(map(int, tau_list)),
            "n_rep": int(n_rep),
            "rng_seed": int(rng_seed),
            "beta_fn": jsonable(beta_fn),
            "output": "mean_median",
        }
        cached = cache_load(cache_dir, "run_heatmap_by_N_tau", payload)
        if cached is not None:
            return cached

    rng = np.random.default_rng(rng_seed)

    mean_mats = {k: np.zeros((len(tau_list), len(N_list))) for k in estimators.keys()}
    median_mats = {k: np.zeros((len(tau_list), len(N_list))) for k in estimators.keys()}
    total_steps = len(N_list) * len(tau_list) * n_rep
    pbar = tqdm(total=total_steps, desc="run_heatmap_by_N_tau")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for i, N in enumerate(N_list):
            N = int(N)
            for j, tau in enumerate(tau_list):
                tau = int(tau)
                m = int(N // (2 * tau))
                if m < 2:
                    for k in mean_mats.keys():
                        mean_mats[k][j, i] = np.nan
                        median_mats[k][j, i] = np.nan
                    pbar.update(n_rep)
                    continue

                errs: Dict[str, List[float]] = {k: [] for k in estimators.keys()}
                for _ in range(n_rep):
                    local = np.random.default_rng(rng.integers(1_000_000_000))
                    beta = beta_fn(local)
                    data = dgp.sample_unpaired(
                        m=m, r_y=tau, r_x=tau, beta=beta, rng=local
                    )

                    for k, est in estimators.items():
                        bhat = est.fit(data, rng=local)
                        errs[k].append(float(np.sum(np.abs(bhat - beta))))
                    pbar.update(1)

                for k in estimators.keys():
                    mean_mats[k][j, i] = np.mean(errs[k])
                    median_mats[k][j, i] = np.median(errs[k])

    pbar.close()
    _emit_unique_warnings(_records_from_caught(caught))
    result = (mean_mats, median_mats)
    if use_cache:
        cache_save(cache_dir, "run_heatmap_by_N_tau", payload, result)
    return result
