from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from dataclasses import dataclass

from unpaired_iv.estimators import (
    TSIV,
    UPGMM,
    Estimator,
    UPGMMConfig,
    UPGMMHDAnalytic,
    UPGMMHDAnalyticConfig,
)
from unpaired_iv_experiments.dgp import (
    DiscreteEnvDGP,
    LowRankEnvDGP,
    LowRankEnvDGPConfig,
    make_sparse_beta,
)
from unpaired_iv_experiments.plotting import apply_mpl_style, plot_grid_experiment
from unpaired_iv_experiments.runners import run_grid_by_rN

from .utils import LABELS_SPARSE, save_pdf


@dataclass(frozen=True)
class Setting5Config:
    """Sparse-beta setting with low-rank environment means."""

    k: int = 60
    d: int = 100
    s_star: int = 10
    r_list: Tuple[int, ...] = (4, 8, 16, 32)
    N_list: Tuple[int, ...] = (400, 800, 1600, 3200, 6400, 12800, 25600)
    n_rep: int = 10


def _build_sparse_lam_boot() -> Dict[str, Estimator]:
    """Sparse-beta estimators using the bootstrap lambda selector (``lam='boot'``)."""
    return {
        "ts_iv": TSIV(),
        "up_gmm": UPGMM(
            UPGMMConfig(
                l1=True,
                use_optimal_weight=True,
                post_refit=True,
                lam="boot",
                boot_reps=100, boot_n_lams=20,
            )
        ),
        "up_gmm_hd_analytic": UPGMMHDAnalytic(
            UPGMMHDAnalyticConfig(
                l1=True,
                post_refit=True,
                lam="boot",
                boot_reps=100, boot_n_lams=20,
                anova=True,
            )
        ),
    }


def main() -> None:
    results_dir = Path("results_current")
    results_dir.mkdir(parents=True, exist_ok=True)
    apply_mpl_style()

    # SeedSequence layout: BASE_SEED -> 5 children -> the 5th child is split
    # into (dgp_ss, run_ss). Matches the layout used by the other Experiment 5
    # entry points so all configurations are RNG-aligned.
    BASE_SEED = 1234
    master_ss = np.random.SeedSequence(BASE_SEED)
    exp_ss = master_ss.spawn(5)
    ss5_dgp, ss5_run = exp_ss[4].spawn(2)

    set5 = Setting5Config()
    est5 = _build_sparse_lam_boot()

    lr_cfg = LowRankEnvDGPConfig(
        gamma_x=1.0 / 5,
        gamma_y=1.0 / 5,
        sigma_u=1.0 / 5,
        sigma_x=1.0,
        sigma_eps=1.0 / 5,
        env_sigma=1.0,
        k=set5.k,
    )
    dgp5 = LowRankEnvDGP(lr_cfg, d=set5.d, rng=np.random.default_rng(ss5_dgp))

    beta_sparse_5 = make_sparse_beta(DiscreteEnvDGP, set5.d, set5.s_star)

    rng_seed5 = int(ss5_run.generate_state(1, dtype=np.uint32)[0])
    print(f"[exp05 lam=boot] rng_seed {rng_seed5}", flush=True)

    res5 = run_grid_by_rN(
        dgp=dgp5,
        estimators=est5,
        r_list=list(set5.r_list),
        N_list=list(set5.N_list),
        beta_fn=beta_sparse_5,
        n_rep=10,
        rng_seed=rng_seed5,
        n_jobs=1,
        use_cache=True,
    )

    fig5 = plot_grid_experiment(
        res5,
        list(set5.r_list),
        LABELS_SPARSE,
        N_list=list(set5.N_list),
        y_lim=(0.1, 30),
    )
    save_pdf(fig5, results_dir, "exp05_lowrank_env_sparse_beta_grid_mae_l1_lam_boot")


if __name__ == "__main__":
    main()
