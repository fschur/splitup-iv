from __future__ import annotations

from typing import Optional

import numpy as np

from ..data import UnpairedIVData


class Estimator:
    """Base interface for unpaired IV estimators."""
    name: str

    def fit(
        self, data: UnpairedIVData, rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        """Fit estimator on unpaired data and return coefficient estimates."""
        raise NotImplementedError
