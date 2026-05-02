"""K-means clustering helpers + evaluation metrics.

Per project rules, scikit-learn is allowed *only* for clustering and metrics.
"""

from typing import Dict

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def run_kmeans(
    X: np.ndarray,
    n_clusters: int = 3,
    random_state: int = 42,
    n_init: int = 10,
) -> Dict[str, np.ndarray]:
    """Fit K-means on ``X`` and return labels + cluster centroids."""
    if X.ndim != 2:
        raise ValueError(f"Expected 2D input, got shape {X.shape}.")
    if n_clusters < 2:
        raise ValueError("n_clusters must be >= 2.")
    if X.shape[0] < n_clusters:
        raise ValueError(
            f"Cannot form {n_clusters} clusters from {X.shape[0]} samples."
        )

    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    labels = km.fit_predict(X)
    return {
        "labels": labels,
        "centroids": km.cluster_centers_,
        "inertia": float(km.inertia_),
        "model": km,
    }


def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    y_true: np.ndarray = None,
) -> Dict[str, float]:
    """Compute internal (and optionally external) clustering metrics.

    Returns
    -------
    dict
        Always contains ``silhouette``, ``calinski_harabasz``,
        ``davies_bouldin``.  When ``y_true`` is provided, also includes
        ``adjusted_rand`` (against the supplied ground truth).
    """
    metrics: Dict[str, float] = {}
    unique = np.unique(labels)
    if unique.size < 2:
        return {
            "silhouette": float("nan"),
            "calinski_harabasz": float("nan"),
            "davies_bouldin": float("nan"),
        }

    metrics["silhouette"] = float(silhouette_score(X, labels))
    metrics["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
    metrics["davies_bouldin"] = float(davies_bouldin_score(X, labels))
    if y_true is not None:
        metrics["adjusted_rand"] = float(adjusted_rand_score(y_true, labels))
    return metrics
