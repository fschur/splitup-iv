from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from unpaired_iv.estimators import (
    UPGMM,
    Estimator,
    UPGMMConfig,
    UPGMMHDAnalytic,
    UPGMMHDAnalyticConfig,
)
from unpaired_iv_experiments.configs import Setting1Config  # noqa: E402
from unpaired_iv_experiments.dgp import (  # noqa: E402
    DiscreteEnvDGP,
    DiscreteEnvDGPConfig,
    ViolationDiscreteEnvDGP,
    ViolationDiscreteEnvDGPConfig,
    make_sparse_beta,
)
from unpaired_iv_experiments.plotting import (  # noqa: E402
    apply_mpl_style,
    plot_grid_experiment,
)
from unpaired_iv_experiments.runners import run_grid_fixed_m_by_N  # noqa: E402

from .utils import LABELS_SPARSE, save_pdf


# Matches the ``DGP_CFG`` used by Experiment 1 in
# ``synthetic_experiments_categorical.py`` so that the ``alpha = 0`` baseline
# of the sensitivity sweep coincides exactly with the original experiment.
DGP_CFG = DiscreteEnvDGPConfig(
    gamma_x=1.0 / 5,
    gamma_y=1.0 / 5,
    sigma_u=1.0 / 5,
    sigma_x=1.0,
    sigma_eps=1.0 / 5,
    env_sigma=1.0,
)


@dataclass(frozen=True)
class SensitivityConfig:
    m: int = Setting1Config.m
    d: int = Setting1Config.d
    s_star: int = Setting1Config.s_star
    N_list: Tuple[int, ...] = Setting1Config.N_list
    alpha_list_excl: Tuple[float, ...] = (0.0, 0.1, 0.4, 0.8)
    alpha_list_cov: Tuple[float, ...] = (0.0, 0.1, 0.25, 0.5)
    n_rep: int = Setting1Config.n_rep

    def alpha_list_for(self, kind: str) -> Tuple[float, ...]:
        """Return the ``alpha`` grid for one violation type."""
        if kind == "excl":
            return self.alpha_list_excl
        if kind == "cov":
            return self.alpha_list_cov
        raise ValueError(f"unknown violation kind: {kind}")


def build_estimators() -> Dict[str, Estimator]:
    return {
        "up_gmm": UPGMM(
            UPGMMConfig(
                l1=True,
                post_refit=True,
                use_optimal_weight=True,
            )
        ),
        "up_gmm_hd_analytic": UPGMMHDAnalytic(
            UPGMMHDAnalyticConfig(
                l1=True,
                post_refit=True,
                anova=True,
            )
        ),
    }


def _make_violation_cfg(
    kind: str, alpha: float
) -> ViolationDiscreteEnvDGPConfig:
    """Construct a violation DGP config matching :data:`DGP_CFG` apart from ``alpha``."""
    return ViolationDiscreteEnvDGPConfig(
        gamma_x=DGP_CFG.gamma_x,
        gamma_y=DGP_CFG.gamma_y,
        sigma_u=DGP_CFG.sigma_u,
        sigma_x=DGP_CFG.sigma_x,
        sigma_eps=DGP_CFG.sigma_eps,
        env_sigma=DGP_CFG.env_sigma,
        eps_env_logstd=DGP_CFG.eps_env_logstd,
        x_env_logstd=DGP_CFG.x_env_logstd,
        alpha_excl=float(alpha) if kind == "excl" else 0.0,
        alpha_cov=float(alpha) if kind == "cov" else 0.0,
    )


def _run_alpha_sweep(
    *,
    kind: str,  # "excl" or "cov"
    cfg: SensitivityConfig,
    rng_seed: int,
    n_jobs: int,
) -> Dict[float, Dict[str, list]]:
    alpha_list = cfg.alpha_list_for(kind)

    beta_fn = make_sparse_beta(DiscreteEnvDGP, cfg.d, cfg.s_star)

    aggregated: Dict[float, Dict[str, list]] = {}
    seed_seq = np.random.SeedSequence(rng_seed)
    sub_seqs = seed_seq.spawn(len(alpha_list))

    for alpha, ss in zip(alpha_list, sub_seqs):
        dgp = ViolationDiscreteEnvDGP(_make_violation_cfg(kind, alpha))
        seed = int(ss.generate_state(1, dtype=np.uint32)[0])

        print(
            f"  running alpha_{kind}={alpha:g} with rng_seed {seed}",
            flush=True,
        )

        res = run_grid_fixed_m_by_N(
            dgp=dgp,
            estimators=build_estimators(),
            m_fixed=cfg.m,
            N_list=list(cfg.N_list),
            beta_fn=beta_fn,
            n_rep=cfg.n_rep,
            rng_seed=seed,
            use_cache=True,
            n_jobs=n_jobs,
        )
        aggregated[float(alpha)] = res

    return aggregated


def _alpha_panel_label(symbol: str):
    """Return a ``panel_label_fn`` printing ``$symbol = value$``."""

    def _fmt(a: float) -> str:
        return f"${symbol}={float(a):g}$"

    return _fmt


def main() -> None:
    """Run the full sensitivity sweep and save both PDFs."""
    results_dir = Path("results_current")
    results_dir.mkdir(parents=True, exist_ok=True)
    apply_mpl_style()

    cfg = SensitivityConfig()
    labels = LABELS_SPARSE

    BASE_SEED = 1234
    master_ss = np.random.SeedSequence(BASE_SEED)
    excl_ss, cov_ss = master_ss.spawn(2)

    memory_safe_n_jobs = 4

    # -------------------------
    # (i) Exclusion-restriction violations: cov(I, eps) != 0
    # -------------------------
    print("running sensitivity sweep: exclusion-restriction violations", flush=True)
    res_excl = _run_alpha_sweep(
        kind="excl",
        cfg=cfg,
        rng_seed=int(excl_ss.generate_state(1, dtype=np.uint32)[0]),
        n_jobs=memory_safe_n_jobs,
    )
    fig_excl = plot_grid_experiment(
        res_excl,
        list(cfg.alpha_list_excl),
        labels,
        N_list=list(cfg.N_list),
        y_lim=(-2, 30),
        panel_label_fn=_alpha_panel_label(r"\alpha_{\mathrm{excl}}"),
    )
    save_pdf(
        fig_excl,
        results_dir,
        "exp_sensitivity_exclusion_restriction_sparse_mae_l1",
    )
    print("finished exclusion-restriction sweep", flush=True)

    # -------------------------
    # (ii) Cross-sample covariance mismatch: cov(I, X) != cov(I_tilde, X_tilde)
    # -------------------------
    print("running sensitivity sweep: cross-sample covariance mismatch", flush=True)
    res_cov = _run_alpha_sweep(
        kind="cov",
        cfg=cfg,
        rng_seed=int(cov_ss.generate_state(1, dtype=np.uint32)[0]),
        n_jobs=memory_safe_n_jobs,
    )
    fig_cov = plot_grid_experiment(
        res_cov,
        list(cfg.alpha_list_cov),
        labels,
        N_list=list(cfg.N_list),
        y_lim=(-2, 30),
        panel_label_fn=_alpha_panel_label(r"\alpha_{\mathrm{cov}}"),
    )
    save_pdf(
        fig_cov,
        results_dir,
        "exp_sensitivity_covariance_mismatch_sparse_mae_l1",
    )
    print("finished covariance-mismatch sweep", flush=True)


if __name__ == "__main__":
    main()
