from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.linalg import solve
from sklearn.linear_model import Lasso

from ..data import UnpairedIVData
from ..linalg import (
    center_cols,
    cross_cov_IX,
    cross_cov_IY,
    safe_cholesky_spd,
    safe_inv_spd,
    weighted_centered_gram,
)
from .base import Estimator


@dataclass(frozen=True)
class UPGMMConfig:
    """Configuration for UPGMM."""

    ridge: float = 1e-10
    use_optimal_weight: bool = True

    l1: bool = False

    # "boot", "heuristic", or a nonnegative float.
    #   - "boot":      multiplier-bootstrap lambda path.
    #   - "heuristic": deterministic lam_scale * sqrt(log(d+1) / eff_n) * alpha_max rule.
    #   - float:       use this lambda directly in _solve_l1_no_refit.
    lam: str | float = "heuristic"

    post_refit: bool = True

    # -------------------- "heuristic" lambda selection ----------------
    # Only consulted when lam == "heuristic".
    lam_scale: float = 1.0
    lam_effective_n: str = "m"  # "m", "N", "min_n", "harmonic"

    # -------------------- bootstrap lambda selection --------------------
    boot_reps: int = 300
    boot_alpha: float = 0.01
    boot_seed: int = 0
    boot_multiplier: str = "rademacher"  # "rademacher" or "gaussian"

    # lambda grid
    boot_n_lams: int = 40
    boot_lam_ratio: float = 1e-5
    boot_max_checked: Optional[int] = None

    # Lasso solver knobs
    lasso_max_iter: int = 500_000
    lasso_tol: float = 1e-5


class UPGMM(Estimator):
    """Unpaired GMM estimator with optional L1 regularization.

    For the sparse case we choose the penalty along a decreasing lasso path by
    comparing the observed weighted moment residual to a multiplier-bootstrap
    critical value. The bootstrap keeps the GMM weight matrix fixed at its
    full-sample estimate and perturbs only the sample moments ``a`` and ``B``.
    """

    name = "up_gmm"

    def __init__(self, cfg: UPGMMConfig = UPGMMConfig()):
        self.cfg = cfg

    # ------------------------------------------------------------------
    # Core moments and weight matrix
    # ------------------------------------------------------------------

    def _omega_hat(self, data: UnpairedIVData, beta_init: np.ndarray) -> np.ndarray:
        Yc = data.Y - data.Y.mean()
        Xb = data.X @ beta_init
        Xb = Xb - Xb.mean()

        n_y, n_x = int(data.n_y), int(data.n_x)
        N = n_y + n_x
        tau = n_y / max(N, 1)
        ttau = n_x / max(N, 1)

        # Chunked computation: avoids allocating (n_y, m) and (n_x, m) temporaries
        # that would otherwise dominate memory for large m (e.g. m=6400 with
        # continuous instruments).
        cov_IY = weighted_centered_gram(data.I_y, Yc)
        cov_ZX = weighted_centered_gram(data.I_x, Xb)

        Omega = (1.0 / max(tau, 1e-12)) * cov_IY + (1.0 / max(ttau, 1e-12)) * cov_ZX
        Omega = 0.5 * (Omega + Omega.T) + self.cfg.ridge * np.eye(data.m)
        return Omega

    def _moments_and_weight(
        self, data: UnpairedIVData
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``a``, ``B``, and the GMM weight matrix ``W``.

        We deliberately use the plain plug-in pilot ``(B'B + ridge I)^{-1} B'a``
        to estimate ``Omega``. This keeps ``UPGMM`` separate from the split-based
        HD estimators.
        """
        a = cross_cov_IY(data.I_y, data.Y)  # (m,)
        B = cross_cov_IX(data.I_x, data.X)  # (m, d)
        d = int(data.d)

        beta0 = solve(B.T @ B + self.cfg.ridge * np.eye(d), B.T @ a)

        if self.cfg.use_optimal_weight:
            Omega = self._omega_hat(data, beta0)
            W = safe_inv_spd(Omega, ridge=self.cfg.ridge)
        else:
            W = np.eye(data.m)
        return a, B, W

    # ------------------------------------------------------------------
    # Weighted lasso helpers
    # ------------------------------------------------------------------

    def _lasso_components(
        self,
        a: np.ndarray,
        B: np.ndarray,
        W: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        L = safe_cholesky_spd(W, ridge=self.cfg.ridge)
        Z = L.T @ B
        y = L.T @ a

        col_scales = np.linalg.norm(Z, axis=0)
        col_scales = np.maximum(col_scales, 1e-12)
        Zs = Z / col_scales[None, :]
        return Zs, y, col_scales

    @staticmethod
    def _alpha_max(Zs: np.ndarray, y: np.ndarray) -> float:
        n_samples = float(max(Zs.shape[0], 1))
        g = Zs.T @ y
        return float(np.max(np.abs(g)) / n_samples)

    def _validate_boot_config(self) -> None:
        if not (0.0 < float(self.cfg.boot_alpha) < 1.0):
            raise ValueError(
                f"boot_alpha must lie in (0, 1), got {self.cfg.boot_alpha}"
            )
        if int(self.cfg.boot_reps) < 1:
            raise ValueError(f"boot_reps must be >= 1, got {self.cfg.boot_reps}")
        if int(self.cfg.boot_n_lams) < 1:
            raise ValueError(f"boot_n_lams must be >= 1, got {self.cfg.boot_n_lams}")
        if not (0.0 < float(self.cfg.boot_lam_ratio) <= 1.0):
            raise ValueError(
                f"boot_lam_ratio must lie in (0, 1], got {self.cfg.boot_lam_ratio}"
            )
        if self.cfg.boot_multiplier not in {"rademacher", "gaussian"}:
            raise ValueError(
                "boot_multiplier must be 'rademacher' or 'gaussian', "
                f"got {self.cfg.boot_multiplier!r}"
            )

    def _lam_grid(self, a: np.ndarray, B: np.ndarray, W: np.ndarray) -> np.ndarray:
        self._validate_boot_config()

        Zs, y, _ = self._lasso_components(a, B, W)
        alpha_max = self._alpha_max(Zs, y)
        if not np.isfinite(alpha_max) or alpha_max <= 0.0:
            return np.array([0.0], dtype=float)

        alpha_min = alpha_max * float(self.cfg.boot_lam_ratio)
        alphas = np.geomspace(alpha_max, alpha_min, int(self.cfg.boot_n_lams))
        return (alphas * float(max(B.shape[1], 1))).astype(float)

    def _solve_l1_no_refit(
        self,
        a: np.ndarray,
        B: np.ndarray,
        W: np.ndarray,
        lam: float,
        *,
        warm_start_model: Optional[Lasso] = None,
    ) -> np.ndarray:
        d = int(B.shape[1])
        if lam <= 0.0:
            A = B.T @ W @ B + self.cfg.ridge * np.eye(d)
            b = B.T @ W @ a
            return solve(A, b)

        Zs, y, col_scales = self._lasso_components(a, B, W)
        alpha = float(lam) / max(float(d), 1.0)

        model = warm_start_model
        if model is None:
            model = Lasso(
                alpha=alpha,
                fit_intercept=False,
                max_iter=self.cfg.lasso_max_iter,
                tol=self.cfg.lasso_tol,
                selection="cyclic",
                warm_start=False,
            )
        else:
            model.alpha = alpha

        model.fit(Zs, y)
        return model.coef_.copy() / col_scales

    # ------------------------------------------------------------------
    # Deterministic ("heuristic") lambda path
    # ------------------------------------------------------------------

    def _effective_n(self, data: UnpairedIVData) -> float:
        mode = self.cfg.lam_effective_n
        if mode == "m":
            return float(data.m)
        if mode == "N":
            return float(data.N)
        if mode == "min_n":
            return float(min(int(data.n_x), int(data.n_y)))
        if mode == "harmonic":
            return float(data.n_x * data.n_y) / max(float(data.n_x + data.n_y), 1.0)
        raise ValueError(f"Unknown lam_effective_n={mode!r}")

    def _solve_l1_heuristic(
        self,
        data: UnpairedIVData,
        a: np.ndarray,
        B: np.ndarray,
        W: np.ndarray,
    ) -> np.ndarray:
        """Deterministic lambda heuristic on the lasso design.

        ``alpha = min(lam_scale * sqrt(log(d+1)/eff_n) * alpha_max, 0.99 * alpha_max)``
        on the same ``(Zs, y, col_scales)`` design that the bootstrap path uses.
        """
        Zs, y, col_scales = self._lasso_components(a, B, W)
        d = int(B.shape[1])
        n_samples = float(max(Zs.shape[0], 1))
        alpha_max = float(np.max(np.abs(Zs.T @ y)) / n_samples)

        eff_n = self._effective_n(data)
        frac = float(self.cfg.lam_scale) * float(
            np.sqrt(np.log(d + 1.0) / max(eff_n, 1.0))
        )
        alpha = float(min(frac * alpha_max, 0.99 * alpha_max))

        model = Lasso(
            alpha=alpha,
            fit_intercept=False,
            max_iter=self.cfg.lasso_max_iter,
            tol=self.cfg.lasso_tol,
            selection="cyclic",
            warm_start=False,
        )
        model.fit(Zs, y)
        return model.coef_.copy() / col_scales

    def _post_refit(
        self,
        a: np.ndarray,
        B: np.ndarray,
        W: np.ndarray,
        beta_l1: np.ndarray,
    ) -> np.ndarray:
        if not self.cfg.post_refit:
            return beta_l1

        d = int(beta_l1.shape[0])
        supp = np.where(np.abs(beta_l1) > 1e-8)[0]
        if supp.size == 0:
            return beta_l1

        Bs = B[:, supp]
        As = Bs.T @ W @ Bs + self.cfg.ridge * np.eye(supp.size)
        bs = Bs.T @ W @ a
        ref = solve(As, bs)

        out = np.zeros(d, dtype=float)
        out[supp] = ref
        return out

    # ------------------------------------------------------------------
    # Bootstrap helpers
    # ------------------------------------------------------------------

    def _rng(self, rng: Optional[np.random.Generator]) -> np.random.Generator:
        return np.random.default_rng(self.cfg.boot_seed) if rng is None else rng

    def _draw_multipliers_single(
        self,
        rng: np.random.Generator,
        n: int,
    ) -> np.ndarray:
        if self.cfg.boot_multiplier == "rademacher":
            g = rng.choice(np.array([-1.0, 1.0]), size=int(n), replace=True)
        else:
            g = rng.normal(0.0, 1.0, size=int(n))
        return g - float(np.mean(g))

    def _generate_bootstrap_draws(
        self,
        rng: np.random.Generator,
        n_x: int,
        n_y: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        B = int(self.cfg.boot_reps)
        gx_draws = np.zeros((B, n_x), dtype=float)
        gy_draws = np.zeros((B, n_y), dtype=float)
        for b in range(B):
            gx_draws[b] = self._draw_multipliers_single(rng, n_x)
            gy_draws[b] = self._draw_multipliers_single(rng, n_y)
        return gx_draws, gy_draws

    def _prep_bootstrap(
        self,
        data: UnpairedIVData,
        W: np.ndarray,
    ) -> Dict[str, np.ndarray | float | int]:
        """Precompute fixed pieces for the moment bootstrap.

        The bootstrap keeps centering and the GMM weight matrix ``W`` fixed at
        their original-sample values and perturbs only the sample moments ``a``
        and ``B``.
        """
        Ix = np.asarray(center_cols(data.I_x), dtype=float)
        Iy = np.asarray(center_cols(data.I_y), dtype=float)
        Xc = np.asarray(center_cols(data.X), dtype=float)
        Yc = np.asarray(data.Y, dtype=float) - float(np.mean(data.Y))

        L = safe_cholesky_spd(W, ridge=self.cfg.ridge)

        return {
            "Ix": Ix,
            "Iy": Iy,
            "Xc": Xc,
            "Yc": Yc,
            "L": L,
            "denom_x": float(max(int(data.n_x) - 1, 1)),
            "denom_y": float(max(int(data.n_y) - 1, 1)),
            "n_x": int(data.n_x),
            "n_y": int(data.n_y),
        }

    def _boot_noise_residual_quantile(
        self,
        beta: np.ndarray,
        pre: Dict[str, np.ndarray | float | int],
        gx_draws: np.ndarray,
        gy_draws: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Bootstrap critical value for ``||L'(da - dB beta)||_2``.

        This approximates the fluctuation of the weighted moment residual with
        the weight matrix fixed at its full-sample estimate.
        """
        q = float(1.0 - float(self.cfg.boot_alpha))

        Ix = np.asarray(pre["Ix"], dtype=float)
        Iy = np.asarray(pre["Iy"], dtype=float)
        Xc = np.asarray(pre["Xc"], dtype=float)
        Yc = np.asarray(pre["Yc"], dtype=float)
        L = np.asarray(pre["L"], dtype=float)
        denom_x = float(pre["denom_x"])
        denom_y = float(pre["denom_y"])

        beta = np.asarray(beta, dtype=float).reshape(-1)
        xbeta = Xc @ beta

        B_reps = int(gx_draws.shape[0])
        norms = np.zeros(B_reps, dtype=float)

        for b in range(B_reps):
            gx = gx_draws[b]
            gy = gy_draws[b]

            da = ((Iy * gy[:, None]).T @ Yc) / denom_y
            dB = ((Ix * gx[:, None]).T @ Xc) / denom_x
            delta = da - dB @ beta
            wdelta = L.T @ delta
            norms[b] = float(np.linalg.norm(wdelta))

        crit = float(np.quantile(norms, q))
        if not np.isfinite(crit) or crit < 0.0:
            crit = 0.0
        return crit, norms

    # ------------------------------------------------------------------
    # Bootstrap lambda selection
    # ------------------------------------------------------------------

    def _choose_lam_bootstrap(
        self,
        data: UnpairedIVData,
        a: np.ndarray,
        B: np.ndarray,
        W: np.ndarray,
        rng: Optional[np.random.Generator],
    ) -> tuple[float, np.ndarray]:
        self._validate_boot_config()
        rng = self._rng(rng)

        lam_grid = self._lam_grid(a, B, W)
        d = int(B.shape[1])

        pre = self._prep_bootstrap(data, W)
        gx_draws, gy_draws = self._generate_bootstrap_draws(
            rng=rng,
            n_x=int(pre["n_x"]),
            n_y=int(pre["n_y"]),
        )

        L = np.asarray(pre["L"], dtype=float)
        Zs, y, col_scales = self._lasso_components(a, B, W)
        model = Lasso(
            alpha=0.0,
            fit_intercept=False,
            max_iter=self.cfg.lasso_max_iter,
            tol=self.cfg.lasso_tol,
            selection="cyclic",
            warm_start=True,
        )

        best_beta = None
        best_lam = float(lam_grid[-1]) if lam_grid.size else 0.0
        max_checked = (
            int(self.cfg.boot_max_checked)
            if self.cfg.boot_max_checked is not None
            else int(lam_grid.size)
        )
        n_to_check = max(1, min(max_checked, int(lam_grid.size)))

        for lam in lam_grid[:n_to_check]:
            lam = float(lam)

            if lam <= 0.0:
                A = B.T @ W @ B + self.cfg.ridge * np.eye(d)
                b = B.T @ W @ a
                beta = solve(A, b)
            else:
                model.alpha = lam / max(float(d), 1.0)
                model.fit(Zs, y)
                beta = model.coef_.copy() / col_scales

            resid = L.T @ (a - B @ beta)
            resid_norm = float(np.linalg.norm(resid))
            crit, _ = self._boot_noise_residual_quantile(beta, pre, gx_draws, gy_draws)

            best_beta = beta
            best_lam = lam
            if resid_norm <= crit:
                return lam, beta

        assert best_beta is not None
        return best_lam, best_beta

    # ------------------------------------------------------------------
    # Public fit
    # ------------------------------------------------------------------

    def fit(
        self,
        data: UnpairedIVData,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        a, B, W = self._moments_and_weight(data)

        if not self.cfg.l1:
            d = int(B.shape[1])
            A = B.T @ W @ B + self.cfg.ridge * np.eye(d)
            b = B.T @ W @ a
            return solve(A, b)

        if isinstance(self.cfg.lam, str):
            if self.cfg.lam == "boot":
                _, beta_hat = self._choose_lam_bootstrap(data, a, B, W, rng)
                return self._post_refit(a, B, W, beta_hat)
            if self.cfg.lam == "heuristic":
                beta_l1 = self._solve_l1_heuristic(data, a, B, W)
                return self._post_refit(a, B, W, beta_l1)
            raise ValueError(
                "cfg.lam must be 'boot', 'heuristic', or a nonnegative float, "
                f"got {self.cfg.lam!r}"
            )

        lam = float(self.cfg.lam)
        if lam < 0.0:
            raise ValueError(f"cfg.lam must be nonnegative, got {lam}")

        beta_l1 = self._solve_l1_no_refit(a, B, W, lam)
        return self._post_refit(a, B, W, beta_l1)
