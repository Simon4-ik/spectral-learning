"""Truncated Singular Value Decomposition implemented from scratch.

We rely only on ``numpy.linalg.svd`` for the underlying factorization and
write the truncation, projection, reconstruction and variance bookkeeping
ourselves.  The class supports two flavours:

* ``center=True`` (default)  -- equivalent to PCA via SVD on centered data.
* ``center=False``           -- a TruncatedSVD-style decomposition that keeps
                                 the raw data (useful for sparse / non-negative
                                 matrices and as a contrast with PCA).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from utils.matrix_operations import mean_center


class SVDFromScratch:
    """Truncated SVD with optional mean centering.

    Parameters
    ----------
    n_components : int, optional
        Number of singular values to retain; ``None`` keeps the full rank.
    center : bool
        Whether to mean-center the matrix before decomposition.  When
        ``True`` the resulting components mirror PCA exactly (up to sign
        ambiguity).

    Attributes
    ----------
    components_ : np.ndarray of shape (n_components, n_features)
        Right singular vectors (rows of Vᵀ) -- the latent axes.
    singular_values_ : np.ndarray of shape (n_components,)
    explained_variance_ : np.ndarray of shape (n_components,)
        ``σ² / (n - 1)`` -- variance captured by each component.
    explained_variance_ratio_ : np.ndarray of shape (n_components,)
    cumulative_variance_ratio_ : np.ndarray of shape (n_components,)
    mean_ : np.ndarray of shape (n_features,) or None
    n_components_ : int
    """

    def __init__(self, n_components: Optional[int] = None, center: bool = True):
        if n_components is not None and n_components < 1:
            raise ValueError("n_components must be >= 1 or None.")
        self.n_components = n_components
        self.center = center
        self.components_: Optional[np.ndarray] = None
        self.singular_values_: Optional[np.ndarray] = None
        self.explained_variance_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None
        self.cumulative_variance_ratio_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.n_components_: Optional[int] = None
        self._U: Optional[np.ndarray] = None
        self._all_singular_values: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "SVDFromScratch":
        """Decompose ``X`` (or its centered version) into U Σ Vᵀ and truncate."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"Expected 2D input, got shape {X.shape}.")
        n_samples, n_features = X.shape
        if n_samples < 2:
            raise ValueError("Need at least 2 samples to fit SVD.")

        if self.center:
            Xw, mean = mean_center(X)
            self.mean_ = mean
        else:
            Xw = X
            self.mean_ = None

        U, s, Vt = np.linalg.svd(Xw, full_matrices=False)

        max_components = min(n_features, n_samples)
        k = self.n_components if self.n_components is not None else max_components
        if k > max_components:
            raise ValueError(
                f"n_components={k} exceeds available components={max_components}."
            )

        # Truncate each factor to the top-k singular values.
        self._U = U[:, :k]
        self.singular_values_ = s[:k]
        self.components_ = Vt[:k]

        explained_variance = (s ** 2) / max(n_samples - 1, 1)
        total_variance = explained_variance.sum()
        if total_variance <= 0:
            raise ValueError("Total variance is zero; data has no information.")

        self.explained_variance_ = explained_variance[:k]
        self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        self.cumulative_variance_ratio_ = np.cumsum(self.explained_variance_ratio_)
        self.n_components_ = k
        self._all_singular_values = s
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project ``X`` onto the truncated right-singular basis."""
        self._check_fitted()
        X = np.asarray(X, dtype=np.float64)
        if self.mean_ is not None:
            X = X - self.mean_
        return X @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        # Re-use the U Σ form -- this avoids a second matrix multiply and
        # gives the same projection that ``transform`` would produce.
        return self._U * self.singular_values_

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Reconstruct an approximation of the original data."""
        self._check_fitted()
        Z = np.asarray(Z, dtype=np.float64)
        if Z.shape[1] != self.n_components_:
            raise ValueError(
                f"Expected {self.n_components_} components, got {Z.shape[1]}."
            )
        Xr = Z @ self.components_
        if self.mean_ is not None:
            Xr = Xr + self.mean_
        return Xr

    def full_variance_ratio(self) -> np.ndarray:
        """All explained variance ratios across the full singular spectrum."""
        self._check_fitted()
        full = (self._all_singular_values ** 2)
        return full / full.sum()

    def reconstruction_error(self, X: np.ndarray) -> float:
        """Mean squared error of the truncated reconstruction."""
        Xr = self.inverse_transform(self.transform(X))
        return float(np.mean((X - Xr) ** 2))

    def _check_fitted(self) -> None:
        if self.components_ is None:
            raise RuntimeError("SVD model is not fitted; call `fit` first.")
