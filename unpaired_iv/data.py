from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UnpairedIVData:
    """Container for unpaired instrument/outcome and instrument/covariate samples."""
    I_y: np.ndarray  # (n_y, m)
    Y: np.ndarray  # (n_y,)
    I_x: np.ndarray  # (n_x, m)
    X: np.ndarray  # (n_x, d)

    @property
    def m(self) -> int:
        """Number of environments (instrument categories)."""
        return int(self.I_y.shape[1])

    @property
    def d(self) -> int:
        """Number of covariates in X."""
        return int(self.X.shape[1])

    @property
    def n_y(self) -> int:
        """Number of Y samples."""
        return int(self.I_y.shape[0])

    @property
    def n_x(self) -> int:
        """Number of X samples."""
        return int(self.I_x.shape[0])

    @property
    def N(self) -> int:
        """Total number of samples (n_x + n_y)."""
        return self.n_y + self.n_x
