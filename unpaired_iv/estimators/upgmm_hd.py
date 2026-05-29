from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from numpy.linalg import solve
from sklearn.linear_model import Lasso

from ..data import UnpairedIVData
from ..instruments import is_one_hot_instrument
from ..linalg import (
    center_cols,
    centered_rowsq,
    cross_cov_IX,
    cross_cov_IY,
    make_psd,
)
from .base import Estimator


@dataclass(frozen=True)
class _MomentPair:
    """Container for the pseudo-regression moments Cxx and Cxy."""

    Cxx: np.ndarray
    Cxy: np.ndarray


@dataclass(frozen=True)
class UPGMMHDConfig:
    ridge: float = 1e-10
    K: int = 2
    redraw_B: int = 10
    l1: bool = False

    # "boot", "heuristic", or a nonnegative float.
    #   - "boot":      multiplier-bootstrap lambda path.
    #   - "heuristic": deterministic lam_scale * sqrt(log(d+1) / eff_n) * alpha_max
    #                  rule on the stacked cross-fold cov design.
    #   - float:       use this lambda directly in _solve_l1_no_refit.
    lam: Union[str, float] = "heuristic"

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


@dataclass(frozen=True)
class UPGMMHDMomentConfig:
    """Configuration for UPGMMHD_Moment."""

    ridge: float = 1e-10
    K: int = 2
    redraw_B: int = 5
    l1: bool = False
    lam_scale: float = 1.0
    post_refit: bool = True
    lam_effective_n: str = "m"  # "m", "N", "min_n", "harmonic"


@dataclass(frozen=True)
class UPGMMHDAnalyticConfig:
    """Configuration for UPGMMHDAnalytic."""

    ridge: float = 1e-10
    l1: bool = False

    # "boot", "heuristic", or a nonnegative float.
    #   - "boot":      multiplier-bootstrap lambda path.
    #   - "heuristic": deterministic lam_scale * sqrt(log(d+1) / eff_n) * alpha_max
    #                  rule on the diag(Cxx)-rescaled design.
    #   - float:       use this lambda directly in _solve_l1_no_refit.
    lam: Union[str, float] = "heuristic"

    post_refit: bool = True
    anova: bool = False

    # -------------------- "heuristic" lambda selection ----------------
    # Only consulted when lam == "heuristic".
    lam_scale: float = 1.0
    lam_effective_n: str = "m"  # "m", "N", "min_n", "harmonic"

    # -------------------- bootstrap lambda selection --------------------
    boot_reps: int = 300
    boot_alpha: float = 0.01
    boot_seed: int = 0
    boot_multiplier: str = "rademacher"

    # lambda grid
    boot_n_lams: int = 40
    boot_lam_ratio: float = 1e-5
    boot_max_checked: Optional[int] = None

    # Lasso solver knobs
    lasso_max_iter: int = 500_000
    lasso_tol: float = 1e-5


class _FoldUtilsMixin:
    """Helpers for unpaired folds and one-hot stratification."""

    @staticmethod
    def _subset_data(
        data: UnpairedIVData,
        ix_x: np.ndarray,
        ix_y: np.ndarray,
    ) -> UnpairedIVData:
        return UnpairedIVData(
            I_y=data.I_y[ix_y],
            Y=data.Y[ix_y],
            I_x=data.I_x[ix_x],
            X=data.X[ix_x],
        )

    @staticmethod
    def _env_labels_onehot(instrument: np.ndarray) -> np.ndarray:
        return np.asarray(np.argmax(instrument, axis=1), dtype=int)

    def _make_stratified_folds_onehot(
        self,
        instrument: np.ndarray,
        n_folds: int,
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        env = self._env_labels_onehot(instrument)
        buckets: list[list[np.ndarray]] = [[] for _ in range(n_folds)]

        for env_id in range(instrument.shape[1]):
            idx_env = np.where(env == env_id)[0]
            if idx_env.size == 0:
                continue
            perm = rng.permutation(idx_env)
            parts = np.array_split(perm, n_folds)
            for k in range(n_folds):
                if parts[k].size > 0:
                    buckets[k].append(parts[k])

        folds: list[np.ndarray] = []
        for parts in buckets:
            if not parts:
                continue
            fold = np.concatenate(parts)
            if fold.size >= 2:
                folds.append(fold)
        return folds


class _PseudoRegressionLassoMixin:
    """Shared helpers for pseudo-regression style lasso problems."""

    cfg: object

    def _lasso_design(self, Cxx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = int(Cxx.shape[0])
        scale = np.linalg.norm(Cxx, axis=0) / np.sqrt(max(d, 1))
        scale = np.maximum(scale, 1e-12)
        Xs = Cxx / scale[None, :]
        return Xs, scale

    def _alpha_max(self, Cxx: np.ndarray, Cxy: np.ndarray) -> float:
        Xs, _ = self._lasso_design(Cxx)
        n_samples = max(int(Xs.shape[0]), 1)
        g = Xs.T @ Cxy
        return float(np.max(np.abs(g)) / n_samples)

    def _lam_grid(self, Cxx: np.ndarray, Cxy: np.ndarray) -> np.ndarray:
        self._validate_boot_config()

        d = int(Cxx.shape[0])
        alpha_max = self._alpha_max(Cxx, Cxy)
        if not np.isfinite(alpha_max) or alpha_max <= 0.0:
            return np.array([0.0], dtype=float)

        alpha_min = alpha_max * float(self.cfg.boot_lam_ratio)
        alphas = np.geomspace(alpha_max, alpha_min, int(self.cfg.boot_n_lams))
        return (alphas * float(max(d, 1))).astype(float)

    def _solve_l1_no_refit(
        self,
        Cxx: np.ndarray,
        Cxy: np.ndarray,
        lam: float,
        *,
        warm_start_model: Optional[Lasso] = None,
    ) -> np.ndarray:
        d = int(Cxx.shape[0])
        if lam <= 0.0:
            return solve(Cxx + self.cfg.ridge * np.eye(d), Cxy)

        alpha = float(lam) / max(float(d), 1.0)
        Xs, scale = self._lasso_design(Cxx)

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

        model.fit(Xs, Cxy)
        return model.coef_.copy() / scale

    def _post_refit(
        self,
        Cxx: np.ndarray,
        Cxy: np.ndarray,
        beta_l1: np.ndarray,
    ) -> np.ndarray:
        if not self.cfg.post_refit:
            return beta_l1

        d = int(beta_l1.shape[0])
        supp = np.where(np.abs(beta_l1) > 1e-8)[0]
        if supp.size == 0:
            return beta_l1

        Z = Cxx[:, supp]
        G = Z.T @ Z + self.cfg.ridge * np.eye(supp.size)
        h = Z.T @ Cxy
        ref = solve(G, h)

        out = np.zeros(d, dtype=float)
        out[supp] = ref
        return out


class _SharedBootstrapLambdaMixin(_PseudoRegressionLassoMixin):
    """Multiplier-bootstrap lambda selector shared by both HD estimators.

    The bootstrap perturbation is calibrated to the analytic SplitUP moment target.
    For ``UPGMMHD`` this is therefore a practical approximation: the Monte-Carlo
    cross-fold estimator is a finite-redraw approximation to the same target.
    """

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

    def _prep_bootstrap(self, data: UnpairedIVData) -> Dict[str, object]:
        """Precompute the pieces needed for the shared bootstrap selector."""
        m = int(data.m)
        d = int(data.d)
        n_x = int(data.n_x)
        n_y = int(data.n_y)

        onehot_x = bool(is_one_hot_instrument(data.I_x))
        onehot_y = bool(is_one_hot_instrument(data.I_y))

        Xc = center_cols(data.X)
        Yc = np.asarray(data.Y, dtype=float) - float(np.mean(data.Y))

        denom_x = float(max(n_x - 1, 1))
        denom_y = float(max(n_y - 1, 1))

        out: Dict[str, object] = {
            "m": m,
            "d": d,
            "n_x": n_x,
            "n_y": n_y,
            "onehot_x": onehot_x,
            "onehot_y": onehot_y,
            "Xc": Xc,
            "Yc": Yc,
            "denom_x": denom_x,
            "denom_y": denom_y,
        }

        if onehot_x and onehot_y:
            env_x = np.asarray(np.argmax(data.I_x, axis=1), dtype=int)
            env_y = np.asarray(np.argmax(data.I_y, axis=1), dtype=int)
            out["env_x"] = env_x
            out["env_y"] = env_y

            S_env = np.zeros((m, d), dtype=float)
            np.add.at(S_env, env_x, Xc)
            covIX = S_env / denom_x

            T_env = np.bincount(env_y, weights=Yc, minlength=m).astype(float)
            covIY = T_env / denom_y

            out["S_env"] = S_env
            out["covIX"] = covIX
            out["covIY"] = covIY
        else:
            Ix = center_cols(data.I_x)
            Iy = center_cols(data.I_y)
            covIX = (Ix.T @ Xc) / denom_x
            covIY = (Iy.T @ Yc) / denom_y

            out["Ix"] = np.asarray(Ix, dtype=float)
            out["Iy"] = np.asarray(Iy, dtype=float)
            out["covIX"] = covIX
            out["covIY"] = covIY

        if onehot_x:
            env_x = np.asarray(np.argmax(data.I_x, axis=1), dtype=int)
            out["env_x"] = env_x

            counts = np.bincount(env_x, minlength=m)
            r = counts.astype(float)
            a_arr = np.floor(r / 2.0)
            b_arr = r - a_arr
            valid = (counts >= 2) & (a_arr > 0) & (b_arr > 0)

            if (
                np.sum(valid) >= 2
                and float(a_arr[valid].sum()) > 0
                and float(b_arr[valid].sum()) > 0
            ):
                weights_env = np.zeros(m, dtype=float)
                weights_env[valid] = (a_arr[valid] * b_arr[valid]) / (
                    r[valid] * (r[valid] - 1.0)
                )

                nA = float(a_arr[valid].sum())
                nB = float(b_arr[valid].sum())

                if "S_env" not in out:
                    S_env = np.zeros((m, d), dtype=float)
                    np.add.at(S_env, env_x, Xc)
                    out["S_env"] = S_env

                out["cxx_mode"] = "categorical"
                out["weights_env"] = weights_env
                out["weights_obs"] = weights_env[env_x]
                out["nA"] = nA
                out["nB"] = nB
                return out

        Ix = center_cols(data.I_x) if "Ix" not in out else out["Ix"]
        Ix = np.asarray(Ix, dtype=float)
        w_row = np.sum(Ix**2, axis=1)

        if n_x >= 4:
            scale = float(n_x) / ((n_x - 1) * (n_x - 2) * (n_x - 2))
        else:
            scale = 1.0 / max(n_x * (n_x - 1), 1)

        out["cxx_mode"] = "generic"
        out["Ix"] = Ix
        out["w_row"] = w_row
        out["scale"] = float(scale)
        return out

    def _boot_noise_residual_quantile(
        self,
        beta: np.ndarray,
        pre: Dict[str, object],
        gx_draws: np.ndarray,
        gy_draws: np.ndarray,
    ) -> Tuple[float, np.ndarray]:
        """Bootstrap critical value for ||(Cxx*-Cxx)beta - (Cxy*-Cxy)||_2."""
        q = float(1.0 - float(self.cfg.boot_alpha))

        m = int(pre["m"])
        Xc = np.asarray(pre["Xc"], dtype=float)
        Yc = np.asarray(pre["Yc"], dtype=float)
        denom_x = float(pre["denom_x"])
        denom_y = float(pre["denom_y"])
        onehot_x = bool(pre["onehot_x"])
        onehot_y = bool(pre["onehot_y"])
        covIX = np.asarray(pre["covIX"], dtype=float)
        covIY = np.asarray(pre["covIY"], dtype=float)

        beta = np.asarray(beta, dtype=float).reshape(-1)
        u_x = Xc @ beta

        B = int(gx_draws.shape[0])
        norms = np.zeros(B, dtype=float)

        cxx_mode = str(pre["cxx_mode"])
        if cxx_mode == "categorical":
            env_x = np.asarray(pre["env_x"], dtype=int)
            S_env = np.asarray(pre["S_env"], dtype=float)
            weights_env = np.asarray(pre["weights_env"], dtype=float)
            weights_obs = np.asarray(pre["weights_obs"], dtype=float)
            nA = float(pre["nA"])
            nB = float(pre["nB"])

            const_cxx = float(m) / (nA * nB)
            sdot = S_env @ beta
        else:
            Ix = np.asarray(pre["Ix"], dtype=float)
            w_row = np.asarray(pre["w_row"], dtype=float)
            scale = float(pre["scale"])

            const_cxx = float(m) * scale
            Sbeta = Ix.T @ u_x

        if onehot_x and onehot_y:
            env_x_c = np.asarray(pre["env_x"], dtype=int)
            env_y_c = np.asarray(pre["env_y"], dtype=int)
        else:
            env_x_c = None
            env_y_c = None
            Ix_cxy = np.asarray(pre["Ix"], dtype=float)
            Iy_cxy = np.asarray(pre["Iy"], dtype=float)

        for b in range(B):
            gx = gx_draws[b]
            gy = gy_draws[b]

            if onehot_x and onehot_y:
                dS = np.zeros((m, Xc.shape[1]), dtype=float)
                np.add.at(dS, env_x_c, Xc * gx[:, None])
                dCovIX = dS / denom_x

                dT = np.bincount(env_y_c, weights=Yc * gy, minlength=m).astype(float)
                dCovIY = dT / denom_y
                dCxy = float(m) * (dCovIX.T @ covIY + covIX.T @ dCovIY)
            else:
                dCovIX = ((Ix_cxy * gx[:, None]).T @ Xc) / denom_x
                dCovIY = ((Iy_cxy * gy[:, None]).T @ Yc) / denom_y
                dCxy = float(m) * (dCovIX.T @ covIY + covIX.T @ dCovIY)

            if cxx_mode == "categorical":
                dS_env = np.zeros_like(S_env)
                np.add.at(dS_env, env_x, Xc * gx[:, None])
                dsdot = np.bincount(env_x, weights=u_x * gx, minlength=m).astype(float)

                term1 = (dS_env * (weights_env * sdot)[:, None]).sum(axis=0)
                term2 = (S_env * (weights_env * dsdot)[:, None]).sum(axis=0)
                d_outer_vec = term1 + term2

                v = weights_obs * gx * u_x
                d_Q_vec = Xc.T @ v
                dCxx_beta = const_cxx * (d_outer_vec - d_Q_vec)
            else:
                dSbeta = (Ix * gx[:, None]).T @ u_x
                tmp1 = (Ix * gx[:, None]) @ Sbeta
                vec1 = Xc.T @ tmp1
                tmp2 = Ix @ dSbeta
                vec2 = Xc.T @ tmp2
                d_term1beta = vec1 + vec2
                d_term2beta = Xc.T @ (w_row * gx * u_x)
                dCxx_beta = const_cxx * (d_term1beta - d_term2beta)

            delta = dCxx_beta - dCxy
            norms[b] = float(np.linalg.norm(delta))

        crit = float(np.quantile(norms, q))
        if not np.isfinite(crit) or crit < 0.0:
            crit = 0.0
        return crit, norms

    def _choose_lam_bootstrap(
        self,
        data: UnpairedIVData,
        moments: _MomentPair,
        rng: Optional[np.random.Generator],
    ) -> Tuple[float, np.ndarray]:
        self._validate_boot_config()
        rng = self._rng(rng)

        Cxx = moments.Cxx
        Cxy = moments.Cxy
        lam_grid = self._lam_grid(Cxx, Cxy)

        pre = self._prep_bootstrap(data)
        gx_draws, gy_draws = self._generate_bootstrap_draws(
            rng=rng,
            n_x=int(pre["n_x"]),
            n_y=int(pre["n_y"]),
        )

        model = Lasso(
            alpha=0.0,
            fit_intercept=False,
            max_iter=self.cfg.lasso_max_iter,
            tol=self.cfg.lasso_tol,
            selection="cyclic",
            warm_start=True,
        )

        best_lam = float(lam_grid[-1]) if lam_grid.size else 0.0
        best_beta: Optional[np.ndarray] = None

        max_checked = (
            int(self.cfg.boot_max_checked)
            if self.cfg.boot_max_checked is not None
            else int(lam_grid.size)
        )
        n_to_check = max(1, min(max_checked, int(lam_grid.size)))

        for lam in lam_grid[:n_to_check]:
            lam = float(lam)
            beta = self._solve_l1_no_refit(
                Cxx,
                Cxy,
                lam,
                warm_start_model=model if lam > 0.0 else None,
            )
            resid = float(np.linalg.norm(Cxx @ beta - Cxy))
            crit, _ = self._boot_noise_residual_quantile(beta, pre, gx_draws, gy_draws)

            best_lam = lam
            best_beta = beta
            if resid <= crit:
                return lam, beta

        assert best_beta is not None
        return best_lam, best_beta


class _BootstrappedHDBase(Estimator, _SharedBootstrapLambdaMixin):
    """Common fit flow for HD estimators using bootstrap lambda selection."""

    cfg: object

    def _compute_moments(
        self,
        data: UnpairedIVData,
        rng: np.random.Generator,
    ) -> _MomentPair:
        raise NotImplementedError

    def _effective_n(self, data: UnpairedIVData) -> float:
        """Map ``cfg.lam_effective_n`` to a numeric ``n`` for the heuristic rule."""
        mode = getattr(self.cfg, "lam_effective_n", "m")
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
        moments: _MomentPair,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Solve the lasso with the deterministic ``lam_scale * sqrt(log(d+1)/eff_n)`` rule.

        Subclasses may override this to use a different lasso design; the
        default uses the shared ``_PseudoRegressionLassoMixin`` design
        (column-norm rescaling of ``Cxx``).
        """
        Cxx = moments.Cxx
        Cxy = moments.Cxy
        d = int(Cxx.shape[0])

        Xs, scale = self._lasso_design(Cxx)
        n_samples = float(max(Xs.shape[0], 1))
        alpha_max = float(np.max(np.abs(Xs.T @ Cxy)) / n_samples)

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
        model.fit(Xs, Cxy)
        return model.coef_.copy() / scale

    def fit(
        self,
        data: UnpairedIVData,
        rng: Optional[np.random.Generator] = None,
        beta_true: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        _ = beta_true
        rng = self._rng(rng)
        moments = self._compute_moments(data, rng)
        Cxx = moments.Cxx
        Cxy = moments.Cxy
        d = int(data.d)

        if not self.cfg.l1:
            return solve(Cxx + self.cfg.ridge * np.eye(d), Cxy)

        if isinstance(self.cfg.lam, str):
            if self.cfg.lam == "boot":
                _, beta_hat = self._choose_lam_bootstrap(data, moments, rng)
                return self._post_refit(Cxx, Cxy, beta_hat)
            if self.cfg.lam == "heuristic":
                beta_l1 = self._solve_l1_heuristic(data, moments, rng)
                return self._post_refit(Cxx, Cxy, beta_l1)
            raise ValueError(
                "cfg.lam must be 'boot', 'heuristic', or a nonnegative float, "
                f"got {self.cfg.lam!r}"
            )

        lam = float(self.cfg.lam)
        if lam < 0.0:
            raise ValueError(f"cfg.lam must be nonnegative, got {lam}")

        beta_l1 = self._solve_l1_no_refit(Cxx, Cxy, lam)
        return self._post_refit(Cxx, Cxy, beta_l1)


class UPGMMHD(_BootstrappedHDBase, _FoldUtilsMixin):
    """Monte-Carlo split-average HD estimator with bootstrap lambda selection."""

    name = "up_gmm_hd"

    def __init__(self, cfg: UPGMMHDConfig = UPGMMHDConfig()):
        if cfg.K < 2:
            raise ValueError("UPGMMHD requires K>=2.")
        self.cfg = cfg

    def _crossfold_covs_once(
        self,
        data: UnpairedIVData,
        rng: np.random.Generator,
    ) -> List[np.ndarray]:
        """One pass of cross-fold ``cov(I, X)`` matrices, one per fold."""
        if is_one_hot_instrument(data.I_x):
            folds = self._make_stratified_folds_onehot(data.I_x, self.cfg.K, rng)
            if len(folds) < 2:
                idx = rng.permutation(data.n_x)
                folds = [f for f in np.array_split(idx, self.cfg.K) if f.size >= 2]
        else:
            idx = rng.permutation(data.n_x)
            folds = [f for f in np.array_split(idx, self.cfg.K) if f.size >= 2]

        covs = [cross_cov_IX(data.I_x[f], data.X[f]) for f in folds]
        return [B for B in covs if np.all(np.isfinite(B))]

    def _solve_l1_heuristic(
        self,
        data: UnpairedIVData,
        moments: _MomentPair,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        The lasso design stacks all per-fold cross-cov matrices from ``redraw_B``
        passes.
        """
        d = int(data.d)
        a = cross_cov_IY(data.I_y, data.Y)

        covs_for_l1: List[np.ndarray] = []
        for _ in range(max(1, int(self.cfg.redraw_B))):
            covs_for_l1.extend(self._crossfold_covs_once(data, rng))

        if len(covs_for_l1) == 0:
            return np.zeros(d, dtype=float)

        Z = np.vstack(covs_for_l1)
        y = np.tile(a, len(covs_for_l1))

        col_scales = np.linalg.norm(Z, axis=0)
        col_scales = np.maximum(col_scales, 1e-12)
        Zs = Z / col_scales[None, :]

        eff_n = self._effective_n(data)
        n_samples = float(max(Zs.shape[0], 1))
        alpha_max = float(np.max(np.abs(Zs.T @ y)) / n_samples)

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

    def _compute_Cxx_crossfold_once_unstratified(
        self,
        data: UnpairedIVData,
        rng: np.random.Generator,
    ) -> np.ndarray:
        idx = rng.permutation(data.n_x)
        folds = [f for f in np.array_split(idx, self.cfg.K) if f.size >= 2]
        covs = [cross_cov_IX(data.I_x[f], data.X[f]) for f in folds]
        return self._crossfold_cov_products(covs, data.m, data.d)

    def _compute_Cxx_crossfold_once_stratified(
        self,
        data: UnpairedIVData,
        rng: np.random.Generator,
    ) -> np.ndarray:
        folds = self._make_stratified_folds_onehot(data.I_x, self.cfg.K, rng)
        if len(folds) < 2:
            return self._compute_Cxx_crossfold_once_unstratified(data, rng)

        covs = [cross_cov_IX(data.I_x[f], data.X[f]) for f in folds]
        return self._crossfold_cov_products(covs, data.m, data.d)

    @staticmethod
    def _crossfold_cov_products(
        covs: List[np.ndarray],
        m: int,
        d: int,
    ) -> np.ndarray:
        if len(covs) < 2:
            return np.zeros((d, d), dtype=float)

        acc = np.zeros((d, d), dtype=float)
        cnt = 0
        for k in range(len(covs)):
            for h in range(len(covs)):
                if h == k:
                    continue
                acc += covs[h].T @ covs[k]
                cnt += 1
        return float(m) * (acc / max(cnt, 1))

    def _compute_Cxx_crossfold_once(
        self,
        data: UnpairedIVData,
        rng: np.random.Generator,
    ) -> np.ndarray:
        if is_one_hot_instrument(data.I_x):
            return self._compute_Cxx_crossfold_once_stratified(data, rng)
        return self._compute_Cxx_crossfold_once_unstratified(data, rng)

    def _compute_Cxx_avg(
        self,
        data: UnpairedIVData,
        rng: np.random.Generator,
    ) -> np.ndarray:
        d = int(data.d)
        Cxx_acc = np.zeros((d, d), dtype=float)
        used = 0
        for _ in range(max(1, int(self.cfg.redraw_B))):
            Cxx_acc += self._compute_Cxx_crossfold_once(data, rng)
            used += 1
        return make_psd(Cxx_acc / max(used, 1), min_eig=self.cfg.ridge)

    @staticmethod
    def _compute_Cxy_full(data: UnpairedIVData) -> np.ndarray:
        covIX = cross_cov_IX(data.I_x, data.X)
        covIY = cross_cov_IY(data.I_y, data.Y)
        return data.m * (covIX.T @ covIY)

    def _compute_moments(
        self,
        data: UnpairedIVData,
        rng: np.random.Generator,
    ) -> _MomentPair:
        return _MomentPair(
            Cxx=self._compute_Cxx_avg(data, rng),
            Cxy=self._compute_Cxy_full(data),
        )


class UPGMMHDAnalytic(_BootstrappedHDBase):
    """Analytic high-dimensional unpaired GMM estimator (SplitUP)."""

    name = "up_gmm_hd_analytic"

    def __init__(self, cfg: UPGMMHDAnalyticConfig = UPGMMHDAnalyticConfig()):
        self.cfg = cfg

    def _solve_l1_heuristic(
        self,
        data: UnpairedIVData,
        moments: _MomentPair,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Lasso design is ``Cxx / sqrt(diag(Cxx))`` (column-rescaled by the diagonal
        of the moment matrix), with
        ``alpha = lam / max(d, 1)`` where ``lam = lam_scale * sqrt(log(d+1)/eff_n)``.
        """
        _ = rng
        Cxx = moments.Cxx
        Cxy = moments.Cxy
        d = int(Cxx.shape[0])

        eff_n = self._effective_n(data)
        lam = float(self.cfg.lam_scale) * float(
            np.sqrt(np.log(d + 1.0) / max(eff_n, 1.0))
        )
        alpha = float(lam) / max(float(d), 1.0)

        D = np.sqrt(np.maximum(np.diag(Cxx), 1e-12))
        Xs = Cxx / D[None, :]

        model = Lasso(
            alpha=alpha,
            fit_intercept=False,
            max_iter=self.cfg.lasso_max_iter,
            tol=self.cfg.lasso_tol,
            selection="cyclic",
            warm_start=False,
        )
        model.fit(Xs, Cxy)
        return model.coef_.copy() / D

    @staticmethod
    def _cxx_categorical_core(
        Xc: np.ndarray,
        env_labels: np.ndarray,
        m: int,
        d: int,
        ridge: float,
    ) -> np.ndarray | None:
        counts = np.bincount(env_labels, minlength=m)
        r = counts.astype(float)
        a_arr = np.floor(r / 2.0)
        b_arr = r - a_arr
        valid = (counts >= 2) & (a_arr > 0) & (b_arr > 0)

        if np.sum(valid) < 2:
            return None

        nA = float(a_arr[valid].sum())
        nB = float(b_arr[valid].sum())
        if nA <= 0 or nB <= 0:
            return None

        weights = np.zeros(m, dtype=float)
        weights[valid] = (a_arr[valid] * b_arr[valid]) / (r[valid] * (r[valid] - 1.0))

        S = np.zeros((m, d), dtype=float)
        np.add.at(S, env_labels, Xc)

        sw = np.sqrt(weights)
        outer_sum = (S * sw[:, None]).T @ (S * sw[:, None])
        Q_sum = (Xc * weights[env_labels][:, None]).T @ Xc

        Cxx = float(m) * ((outer_sum - Q_sum) / (nA * nB))
        return make_psd(Cxx, min_eig=ridge) + ridge * np.eye(d)

    @staticmethod
    def _cxy_onehot_core(
        X: np.ndarray,
        Y: np.ndarray,
        env_x: np.ndarray,
        env_y: np.ndarray,
        m: int,
    ) -> np.ndarray:
        Xc = center_cols(X)
        Yc = Y - Y.mean()
        n_x = X.shape[0]
        n_y = Y.shape[0]

        S = np.zeros((m, X.shape[1]), dtype=float)
        np.add.at(S, env_x, Xc)
        covIX = S / max(n_x - 1, 1)

        T = np.bincount(env_y, weights=Yc, minlength=m).astype(float)
        covIY = T / max(n_y - 1, 1)
        return float(m) * (covIX.T @ covIY)

    def _Cxx_analytic_generic(self, data: UnpairedIVData) -> np.ndarray:
        n = int(data.n_x)
        d = int(data.d)

        # Avoid allocating center_cols(I_x) (an (n, m) copy) and Ix**2 (another
        # (n, m) temporary). Use the identities
        #   Ic.T @ Xc = I.T @ X - n * mu_I mu_X^T
        # and a chunked row-wise squared norm for w.
        mu_I = data.I_x.mean(axis=0)  # (m,)
        mu_X = data.X.mean(axis=0)  # (d,)

        S = data.I_x.T @ data.X - n * np.outer(mu_I, mu_X)  # (m, d)
        term1 = S.T @ S

        w = centered_rowsq(data.I_x)  # (n,)
        Xc = data.X - mu_X  # (n, d) — small, d is the covariate dim
        term2 = (Xc * w[:, None]).T @ Xc

        if n >= 4:
            scale = float(n) / ((n - 1) * (n - 2) * (n - 2))
        else:
            scale = 1.0 / max(n * (n - 1), 1)

        Cxx = data.m * scale * (term1 - term2)
        return make_psd(Cxx, min_eig=self.cfg.ridge) + self.cfg.ridge * np.eye(d)

    def _Cxx_analytic_categorical(self, data: UnpairedIVData) -> np.ndarray:
        Xc = center_cols(data.X)
        env_labels = np.argmax(data.I_x, axis=1)
        result = self._cxx_categorical_core(
            Xc,
            env_labels,
            int(data.m),
            int(data.d),
            float(self.cfg.ridge),
        )
        if result is None:
            return self._Cxx_analytic_generic(data)
        return result

    def _Cxx_analytic_categorical_anova(self, data: UnpairedIVData) -> np.ndarray:
        Xc = center_cols(data.X)
        m = int(data.m)
        d = int(data.d)
        idx_by_env = [np.where(data.I_x[:, e] > 0.5)[0] for e in range(m)]

        kept = [e for e in range(m) if idx_by_env[e].size >= 2]
        if len(kept) < 2:
            return self._Cxx_analytic_generic(data)

        r = np.array([idx_by_env[e].size for e in kept], dtype=float)
        w = r / float(np.sum(r))

        mus = []
        Ms = []
        for e in kept:
            ix = idx_by_env[e]
            re = ix.size
            Xe = Xc[ix]
            S = Xe.sum(axis=0)
            Q = Xe.T @ Xe
            mus.append(S / re)
            Ms.append((np.outer(S, S) - Q) / (re * (re - 1)))

        Mu = np.stack(mus, axis=0)
        Mstack = np.stack(Ms, axis=0)

        E_same = np.tensordot(w, Mstack, axes=(0, 0))
        sum_mu = (w[:, None] * Mu).sum(axis=0)
        same_pair_mu = (
            (w**2)[:, None, None] * (Mu[:, :, None] * Mu[:, None, :])
        ).sum(axis=0)
        cross_env = np.outer(sum_mu, sum_mu) - same_pair_mu
        same_env = np.tensordot(w**2, Mstack, axes=(0, 0))
        Cxx = E_same - (cross_env + same_env)

        return make_psd(Cxx, min_eig=self.cfg.ridge) + self.cfg.ridge * np.eye(d)

    def _Cxx_analytic(self, data: UnpairedIVData) -> np.ndarray:
        if is_one_hot_instrument(data.I_x):
            if self.cfg.anova:
                return self._Cxx_analytic_categorical_anova(data)
            return self._Cxx_analytic_categorical(data)
        return self._Cxx_analytic_generic(data)

    def _Cxy_full(self, data: UnpairedIVData) -> np.ndarray:
        if is_one_hot_instrument(data.I_x) and is_one_hot_instrument(data.I_y):
            env_x = np.argmax(data.I_x, axis=1)
            env_y = np.argmax(data.I_y, axis=1)
            return self._cxy_onehot_core(data.X, data.Y, env_x, env_y, int(data.m))

        covIX = cross_cov_IX(data.I_x, data.X)
        covIY = cross_cov_IY(data.I_y, data.Y)
        return data.m * (covIX.T @ covIY)

    def _compute_moments(
        self,
        data: UnpairedIVData,
        rng: np.random.Generator,
    ) -> _MomentPair:
        _ = rng
        return _MomentPair(Cxx=self._Cxx_analytic(data), Cxy=self._Cxy_full(data))


class UPGMMHD_Moment(Estimator, _PseudoRegressionLassoMixin, _FoldUtilsMixin):
    """Moment-lasso HD variant kept separate from the bootstrap-based HD estimators."""

    name = "up_gmm_hd_moment"

    def __init__(self, cfg: UPGMMHDMomentConfig = UPGMMHDMomentConfig()):
        if cfg.K < 2:
            raise ValueError("UPGMMHD_Moment requires K>=2.")
        self.cfg = cfg

    def _make_folds(
        self,
        data: UnpairedIVData,
        rng: np.random.Generator,
    ) -> List[np.ndarray]:
        idx = np.arange(data.n_x)
        if not is_one_hot_instrument(data.I_x):
            perm = rng.permutation(idx)
            return [f for f in np.array_split(perm, self.cfg.K) if f.size >= 2]

        folds = self._make_stratified_folds_onehot(data.I_x, self.cfg.K, rng)
        if len(folds) >= 2:
            return folds

        perm = rng.permutation(idx)
        return [f for f in np.array_split(perm, self.cfg.K) if f.size >= 2]

    def _fold_covIX_once(
        self,
        data: UnpairedIVData,
        rng: np.random.Generator,
    ) -> List[np.ndarray]:
        folds = self._make_folds(data, rng)
        covs = [cross_cov_IX(data.I_x[f], data.X[f]) for f in folds]
        return [B for B in covs if np.all(np.isfinite(B))]

    @staticmethod
    def _compute_Cxy_full(data: UnpairedIVData) -> np.ndarray:
        covIX = cross_cov_IX(data.I_x, data.X)
        covIY = cross_cov_IY(data.I_y, data.Y)
        return data.m * (covIX.T @ covIY)

    @staticmethod
    def _compute_Cxx_from_covs(
        data: UnpairedIVData,
        covs: List[np.ndarray],
    ) -> np.ndarray:
        d = int(data.d)
        if len(covs) < 2:
            B = cross_cov_IX(data.I_x, data.X)
            return B.T @ B

        acc = np.zeros((d, d), dtype=float)
        cnt = 0
        for k in range(len(covs)):
            for h in range(len(covs)):
                if h == k:
                    continue
                acc += covs[h].T @ covs[k]
                cnt += 1
        return data.m * (acc / max(cnt, 1))

    def _effective_n(self, data: UnpairedIVData) -> float:
        if self.cfg.lam_effective_n == "m":
            return float(data.m)
        if self.cfg.lam_effective_n == "N":
            return float(data.N)
        if self.cfg.lam_effective_n == "min_n":
            return float(min(data.n_x, data.n_y))
        if self.cfg.lam_effective_n == "harmonic":
            return float(data.n_x * data.n_y) / max(float(data.n_x + data.n_y), 1.0)
        raise ValueError(f"Unknown lam_effective_n={self.cfg.lam_effective_n!r}")

    def fit(
        self,
        data: UnpairedIVData,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        rng = np.random.default_rng() if rng is None else rng
        d = int(data.d)
        Cxy = self._compute_Cxy_full(data)

        Cxx_acc = np.zeros((d, d), dtype=float)
        used = 0
        covs_for_l1: List[np.ndarray] = []

        for _ in range(max(1, int(self.cfg.redraw_B))):
            covs = self._fold_covIX_once(data, rng)
            if len(covs) >= 2:
                Cxx_acc += self._compute_Cxx_from_covs(data, covs)
                used += 1
            if self.cfg.l1:
                covs_for_l1.extend(covs)

        if used == 0:
            B = cross_cov_IX(data.I_x, data.X)
            Cxx = make_psd(B.T @ B, min_eig=self.cfg.ridge)
        else:
            Cxx = make_psd(Cxx_acc / used, min_eig=self.cfg.ridge)

        if not self.cfg.l1:
            return solve(Cxx + self.cfg.ridge * np.eye(d), Cxy)

        a = cross_cov_IY(data.I_y, data.Y)
        if len(covs_for_l1) == 0:
            return np.zeros(d)

        Z = np.vstack(covs_for_l1)
        y = np.tile(a, len(covs_for_l1))

        col_scales = np.linalg.norm(Z, axis=0)
        col_scales = np.maximum(col_scales, 1e-12)
        Zs = Z / col_scales[None, :]

        eff_n = self._effective_n(data)
        n_samples = float(Zs.shape[0])
        alpha_max = np.max(np.abs(Zs.T @ y)) / max(n_samples, 1.0)
        frac = self.cfg.lam_scale * np.sqrt(np.log(d + 1.0) / max(eff_n, 1.0))
        alpha = min(frac * alpha_max, 0.99 * alpha_max)

        model = Lasso(alpha=alpha, fit_intercept=False, max_iter=50000, tol=1e-4)
        model.fit(Zs, y)
        beta_l1 = model.coef_.copy() / col_scales
        return self._post_refit(Cxx, Cxy, beta_l1)
