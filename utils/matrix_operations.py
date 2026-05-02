"""Reusable matrix-level operations used by both PCA and SVD models."""

from typing import Tuple

import numpy as np


def mean_center(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Subtract the column mean from each column of ``X``.

    Returns
    -------
    Xc : np.ndarray
        Mean-centered version of X.
    mean : np.ndarray of shape (n_features,)
        The per-column mean that was subtracted.
    """
    _check_2d(X)
    mean = X.mean(axis=0)
    return X - mean, mean


def standardize(
    X: np.ndarray, with_std: bool = True, eps: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score standardize columns: subtract mean, divide by std.

    Parameters
    ----------
    X : np.ndarray
    with_std : bool
        If False, only mean-center.
    eps : float
        Floor for std to avoid division by zero.

    Returns
    -------
    Xs : np.ndarray
        Standardized matrix.
    mean : np.ndarray of shape (n_features,)
    std : np.ndarray of shape (n_features,)
    """
    _check_2d(X)
    mean = X.mean(axis=0)
    if with_std:
        std = X.std(axis=0, ddof=0)
        std_safe = np.where(std < eps, 1.0, std)
        return (X - mean) / std_safe, mean, std
    std = np.ones(X.shape[1])
    return X - mean, mean, std


def covariance_matrix(X: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Compute the sample covariance matrix of mean-centered or raw data.

    Implementation: ``(Xc.T @ Xc) / (n - ddof)`` after mean centering.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
    ddof : int
        Delta degrees of freedom. Default 1 (sample covariance).

    Returns
    -------
    np.ndarray of shape (n_features, n_features)
    """
    _check_2d(X)
    n_samples = X.shape[0]
    if n_samples <= ddof:
        raise ValueError(
            f"Need more samples than ddof: n={n_samples}, ddof={ddof}."
        )
    Xc, _ = mean_center(X)
    return (Xc.T @ Xc) / (n_samples - ddof)


def sort_eigenpairs(
    eigenvalues: np.ndarray, eigenvectors: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Sort an eigendecomposition in descending order of eigenvalue.

    Real parts are taken to discard tiny imaginary residue from
    ``numpy.linalg.eig`` on symmetric matrices.
    """
    eigenvalues = np.real(eigenvalues)
    eigenvectors = np.real(eigenvectors)
    order = np.argsort(eigenvalues)[::-1]
    return eigenvalues[order], eigenvectors[:, order]


def select_k_by_variance(
    explained_variance_ratio: np.ndarray, threshold: float = 0.95
) -> int:
    """Smallest ``k`` whose cumulative variance ratio reaches ``threshold``.

    Parameters
    ----------
    explained_variance_ratio : np.ndarray
        Per-component variance ratios (e.g. ``model.full_variance_ratio()``).
    threshold : float
        Target cumulative variance, in (0, 1].

    Returns
    -------
    int
        Minimum number of components needed to retain ``threshold`` of the
        total variance.  Always at least 1.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must lie in (0, 1].")
    explained_variance_ratio = np.asarray(explained_variance_ratio)
    if explained_variance_ratio.size == 0:
        raise ValueError("explained_variance_ratio is empty.")
    cumulative = np.cumsum(explained_variance_ratio)
    k = int(np.searchsorted(cumulative, threshold) + 1)
    return min(k, explained_variance_ratio.size)


def top_feature_contributors(
    components: np.ndarray, feature_names, top_n: int = 3
):
    """Rank the strongest feature loadings for each component.

    Parameters
    ----------
    components : np.ndarray of shape (n_components, n_features)
        Rows of Vᵀ (or PCA's ``components_``).
    feature_names : iterable of str
    top_n : int
        How many top-magnitude features to return per component.

    Returns
    -------
    list of list of (feature_name, loading) tuples
        One inner list per component, sorted by ``|loading|`` descending.
    """
    feature_names = list(feature_names)
    if components.shape[1] != len(feature_names):
        raise ValueError(
            f"components has {components.shape[1]} features but "
            f"{len(feature_names)} names were given."
        )
    rankings = []
    for row in components:
        order = np.argsort(np.abs(row))[::-1][:top_n]
        rankings.append([(feature_names[i], float(row[i])) for i in order])
    return rankings


def _check_2d(X: np.ndarray) -> None:
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {X.shape}.")
