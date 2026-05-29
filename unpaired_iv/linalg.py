from __future__ import annotations

import numpy as np


def center_cols(A: np.ndarray) -> np.ndarray:
    """Center columns of a matrix."""
    return A - A.mean(axis=0, keepdims=True)


def make_psd(A: np.ndarray, min_eig: float = 1e-10) -> np.ndarray:
    """Project a matrix to the nearest PSD matrix by eigenvalue clipping."""
    A = 0.5 * (A + A.T)
    w, V = np.linalg.eigh(A)
    w = np.maximum(w, min_eig)
    A_psd = V @ np.diag(w) @ V.T
    # Re-symmetrize to avoid tiny numerical asymmetries breaking downstream Cholesky.
    return 0.5 * (A_psd + A_psd.T)


def safe_inv_spd(A: np.ndarray, ridge: float = 1e-10) -> np.ndarray:
    """Compute a stable inverse of an SPD matrix with ridge regularization."""
    A = 0.5 * (A + A.T) + ridge * np.eye(A.shape[0])
    w, V = np.linalg.eigh(A)
    w = np.maximum(w, ridge)
    Ainv = V @ np.diag(1.0 / w) @ V.T
    return 0.5 * (Ainv + Ainv.T)


def safe_cholesky_spd(
    A: np.ndarray,
    *,
    ridge: float = 1e-10,
    max_tries: int = 5,
    jitter_mult: float = 10.0,
) -> np.ndarray:
    """Compute a stable Cholesky factor of an SPD matrix with jitter."""
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("safe_cholesky_spd expects a square 2D array.")

    S = 0.5 * (A + A.T)
    n = S.shape[0]

    # Scale a baseline jitter to the matrix magnitude to behave well across sizes.
    diag_scale = float(np.mean(np.abs(np.diag(S)))) if n > 0 else 0.0
    base = max(float(ridge), 1e-15 * max(1.0, diag_scale))
    I = np.eye(n)

    jitter = base
    last_err: Exception | None = None
    for _ in range(max_tries):
        try:
            return np.linalg.cholesky(S + jitter * I)
        except np.linalg.LinAlgError as e:
            last_err = e
            jitter *= float(jitter_mult)

    # Final fallback: explicit eigenvalue clipping at the final jitter level.
    w, V = np.linalg.eigh(S)
    w = np.maximum(w, jitter)
    S_psd = V @ np.diag(w) @ V.T
    S_psd = 0.5 * (S_psd + S_psd.T)
    try:
        return np.linalg.cholesky(S_psd)
    except np.linalg.LinAlgError:
        # Re-raise the original error for a clearer message.
        if last_err is not None:
            raise last_err
        raise np.linalg.LinAlgError("Matrix is not positive definite")


def cross_cov_IX(I: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Compute cross-covariance between instruments and covariates.

    Avoids materializing ``center_cols(I)`` or ``center_cols(X)`` (which each
    would be (n, m) / (n, d) copies). Instead uses the identity
    ``cov(I, X) = (I^T X - n * mu_I mu_X^T) / (n - 1)``.
    """
    n = I.shape[0]
    if n <= 0:
        return np.zeros((I.shape[1], X.shape[1]), dtype=float)
    mu_I = I.mean(axis=0)  # (m,)
    mu_X = X.mean(axis=0)  # (d,)
    return (I.T @ X - n * np.outer(mu_I, mu_X)) / max(n - 1, 1)


def cross_cov_IY(I: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Compute cross-covariance between instruments and outcomes.

    Avoids materializing ``center_cols(I)`` (an (n, m) copy). Uses
    ``cov(I, Y) = (I^T Y - n * mu_I * mu_Y) / (n - 1)``.
    """
    n = I.shape[0]
    if n <= 0:
        return np.zeros(I.shape[1], dtype=float)
    mu_I = I.mean(axis=0)  # (m,)
    mu_Y = float(Y.mean())
    return (I.T @ Y - n * mu_I * mu_Y) / max(n - 1, 1)


def weighted_centered_gram(
    I: np.ndarray,
    w: np.ndarray,
    *,
    chunk: int = 4096,
) -> np.ndarray:
    """Sample covariance of the rows of ``(I - col_mean(I)) * w[:, None]``.

    Equivalent to::

        Ic = I - I.mean(axis=0, keepdims=True)
        J = Ic * w[:, None]
        Jc = J - J.mean(axis=0, keepdims=True)
        return (Jc.T @ Jc) / max(n - 1, 1)

    but uses at most O(chunk * m + m^2) memory instead of O(n * m). This matters
    a lot for large m (e.g. continuous instruments with m ~ 6400 and n ~ 25000,
    where the naive (n, m) intermediates exceed 1 GB each).
    """
    n, m = I.shape
    if w.shape != (n,):
        raise ValueError(
            f"weighted_centered_gram: w.shape={w.shape} must equal (I.shape[0],)=({n},)"
        )
    if n <= 0:
        return np.zeros((m, m), dtype=float)

    mu_I = I.mean(axis=0)  # (m,)

    G = np.zeros((m, m), dtype=float)
    s = np.zeros(m, dtype=float)
    cs = max(int(chunk), 1)

    for start in range(0, n, cs):
        end = min(start + cs, n)
        Iw = I[start:end] - mu_I  # (chunk, m) — only large temporary per iter
        Iw *= w[start:end, None]
        G += Iw.T @ Iw
        s += Iw.sum(axis=0)

    mu_J = s / n
    G -= n * np.outer(mu_J, mu_J)
    return G / max(n - 1, 1)


def argmax_abs_rowwise(A: np.ndarray, *, chunk: int = 4096) -> np.ndarray:
    """Per-row argmax of ``|A|`` without forming the full ``np.abs(A)`` array.

    Equivalent to ``np.argmax(np.abs(A), axis=1)`` but caps temporary memory at
    ``O(chunk * A.shape[1])`` instead of ``O(A.size)``. This matters for the
    continuous DGPs where ``A`` can be a ~1 GB (n, m) instrument matrix.
    """
    n = A.shape[0]
    out = np.empty(n, dtype=np.intp)
    if n == 0:
        return out
    cs = max(int(chunk), 1)
    for start in range(0, n, cs):
        end = min(start + cs, n)
        out[start:end] = np.argmax(np.abs(A[start:end]), axis=1)
    return out


def centered_rowsq(I: np.ndarray, *, chunk: int = 4096) -> np.ndarray:
    """Per-row squared norm of ``I - col_mean(I)`` without forming the (n, m) copy.

    Equivalent to ``np.sum((I - I.mean(axis=0, keepdims=True)) ** 2, axis=1)``,
    but uses O(chunk * m) memory instead of O(n * m).
    """
    n, m = I.shape
    out = np.empty(n, dtype=float)
    if n == 0:
        return out

    mu_I = I.mean(axis=0)  # (m,)
    cs = max(int(chunk), 1)
    for start in range(0, n, cs):
        end = min(start + cs, n)
        Ic = I[start:end] - mu_I  # (chunk, m)
        out[start:end] = np.einsum("ij,ij->i", Ic, Ic)
    _ = m
    return out
