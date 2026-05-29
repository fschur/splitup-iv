from __future__ import annotations

import numpy as np


def is_one_hot_instrument(I: np.ndarray, tol: float = 1e-8) -> bool:
    """Check whether the instrument matrix is one-hot."""
    if I.ndim != 2 or I.shape[1] < 2:
        return False

    rs = I.sum(axis=1)
    if not np.allclose(rs, 1.0, atol=tol):
        return False

    if not np.all((I >= -tol) & (I <= 1.0 + tol)):
        return False

    near01 = (np.abs(I) <= tol) | (np.abs(I - 1.0) <= tol)
    if not np.all(near01):
        return False

    ones_per_row = (np.abs(I - 1.0) <= tol).sum(axis=1)
    return bool(np.all(ones_per_row == 1))
