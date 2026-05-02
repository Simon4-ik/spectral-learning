"""Principal Component Analysis implemented from scratch.

This module deliberately avoids ``sklearn.decomposition.PCA``.  We use only
NumPy for matrix algebra and ``numpy.linalg.eig`` for the eigendecomposition,
implementing every other step (centering, covariance, sorting, projection,
reconstruction) by hand so the algorithm is fully transparent.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from utils.matrix_operations import covariance_matrix, mean_center, sort_eigenpairs


class PCAFromScratch:
    """PCA via covariance-matrix eigendecomposition.

    Parameters
    ----------
    n_components : int, optional
        Number of principal components to keep.  If ``None``, all components
        are retained (useful for inspecting the full variance spectrum).

    Attributes
    ----------
    components_ : np.ndarray of shape (n_components, n_features)
        Principal axes, one per row.
    explained_variance_ : np.ndarray of shape (n_components,)
        Eigenvalues of the covariance matrix (variance captured per axis).
    explained_variance_ratio_ : np.ndarray of shape (n_components,)
        Fraction of total variance attributable to each axis.
    cumulative_variance_ratio_ : np.ndarray of shape (n_components,)
        Running sum of ``explained_variance_ratio_``.
    mean_ : np.ndarray of shape (n_features,)
        Per-feature mean learned during ``fit``.
    n_components_ : int
        Effective number of components retained.
    """

    def __init__(self, n_components: Optional[int] = None):
        if n_components is not None and n_components < 1:
            raise ValueError("n_components must be >= 1 or None.")
        self.n_components = n_components
        self.components_: Optional[np.ndarray] = None
        self.explained_variance_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None
        self.cumulative_variance_ratio_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.n_components_: Optional[int] = None
        self._all_eigenvalues: Optional[np.ndarray] = None
        self._all_eigenvectors: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "PCAFromScratch":
        """Learn the principal components from ``X``.

        Steps:
          1. Mean center the data.
          2. Build the sample covariance matrix.
          3. Eigendecompose with ``numpy.linalg.eig``.
          4. Sort eigenpairs by descending eigenvalue.
          5. Slice the top ``n_components`` axes.
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"Expected 2D input, got shape {X.shape}.")
        n_samples, n_features = X.shape
        if n_samples < 2:
            raise ValueError("Need at least 2 samples to fit PCA.")

        Xc, mean = mean_center(X)
        cov = covariance_matrix(Xc, ddof=1)

        eigvals, eigvecs = np.linalg.eig(cov)
        eigvals, eigvecs = sort_eigenpairs(eigvals, eigvecs)

        eigvals = np.clip(eigvals, a_min=0.0, a_max=None)

        max_components = min(n_features, n_samples - 1)
        k = self.n_components if self.n_components is not None else max_components
        if k > max_components:
            raise ValueError(
                f"n_components={k} exceeds available components={max_components}."
            )

        total_variance = eigvals.sum()
        if total_variance <= 0:
            raise ValueError("Total variance is zero; data has no information.")

        self.mean_ = mean
        self._all_eigenvalues = eigvals
        self._all_eigenvectors = eigvecs
        self.explained_variance_ = eigvals[:k]
        self.components_ = eigvecs[:, :k].T
        self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        self.cumulative_variance_ratio_ = np.cumsum(self.explained_variance_ratio_)
        self.n_components_ = k
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project ``X`` onto the learned principal axes."""
        self._check_fitted()
        X = np.asarray(X, dtype=np.float64)
        if X.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"Expected {self.mean_.shape[0]} features, got {X.shape[1]}."
            )
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Lift a projected matrix back to the original feature space."""
        self._check_fitted()
        Z = np.asarray(Z, dtype=np.float64)
        if Z.shape[1] != self.n_components_:
            raise ValueError(
                f"Expected {self.n_components_} components, got {Z.shape[1]}."
            )
        return Z @ self.components_ + self.mean_

    def full_variance_ratio(self) -> np.ndarray:
        """All explained variance ratios (regardless of ``n_components``)."""
        self._check_fitted()
        total = self._all_eigenvalues.sum()
        return self._all_eigenvalues / total

    def reconstruction_error(self, X: np.ndarray) -> float:
        """Mean squared error between ``X`` and its low-rank reconstruction."""
        Xr = self.inverse_transform(self.transform(X))
        return float(np.mean((X - Xr) ** 2))

    def _check_fitted(self) -> None:
        if self.components_ is None:
            raise RuntimeError("PCA model is not fitted; call `fit` first.")
