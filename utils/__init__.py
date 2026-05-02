"""Utility package for data loading, matrix operations, clustering and visualization."""

from .data_loader import load_wine_quality, preprocess_features
from .matrix_operations import (
    mean_center,
    standardize,
    covariance_matrix,
    select_k_by_variance,
    top_feature_contributors,
)
from .clustering import run_kmeans, evaluate_clustering
from .visualization import (
    plot_cumulative_variance,
    plot_variance_comparison,
    plot_2d_scatter,
    plot_3d_scatter,
    plot_clusters_2d,
    plot_reconstruction_error,
    plot_component_heatmap,
    plot_subset_comparison,
    plot_method_comparison,
)

__all__ = [
    "load_wine_quality",
    "preprocess_features",
    "mean_center",
    "standardize",
    "covariance_matrix",
    "select_k_by_variance",
    "top_feature_contributors",
    "run_kmeans",
    "evaluate_clustering",
    "plot_cumulative_variance",
    "plot_variance_comparison",
    "plot_2d_scatter",
    "plot_3d_scatter",
    "plot_clusters_2d",
    "plot_reconstruction_error",
    "plot_component_heatmap",
    "plot_subset_comparison",
    "plot_method_comparison",
]
