"""Plotting helpers built on Matplotlib + Seaborn.

All functions accept an optional ``save_path``; if provided the figure is
saved before being shown/closed.  Set ``show=False`` to suppress display
(useful for batch runs).
"""

from pathlib import Path
from typing import Iterable, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Import 3D toolkit so projection="3d" is registered.
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

sns.set_theme(style="whitegrid", context="notebook")


def _finalize(fig: plt.Figure, save_path: Optional[Path], show: bool) -> None:
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_cumulative_variance(
    explained_variance_ratio: np.ndarray,
    title: str = "Cumulative Explained Variance",
    threshold: float = 0.95,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """Bar + line plot of per-component and cumulative variance."""
    explained_variance_ratio = np.asarray(explained_variance_ratio)
    cumulative = np.cumsum(explained_variance_ratio)
    n = len(explained_variance_ratio)
    idx = np.arange(1, n + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(idx, explained_variance_ratio, alpha=0.55, label="Per component")
    ax.plot(idx, cumulative, "o-", color="crimson", label="Cumulative")
    ax.axhline(threshold, ls="--", color="gray", lw=1, label=f"{threshold:.0%} threshold")
    ax.set_xlabel("Component")
    ax.set_ylabel("Variance explained")
    ax.set_title(title)
    ax.set_xticks(idx)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center right")
    fig.tight_layout()
    _finalize(fig, save_path, show)
    return fig


def plot_variance_comparison(
    pca_ratio: np.ndarray,
    svd_ratio: np.ndarray,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """Side-by-side cumulative variance of PCA vs. SVD."""
    pca_cum = np.cumsum(pca_ratio)
    svd_cum = np.cumsum(svd_ratio)
    n = max(len(pca_cum), len(svd_cum))
    idx = np.arange(1, n + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    axes[0].bar(np.arange(1, len(pca_ratio) + 1), pca_ratio, color="steelblue")
    axes[0].plot(np.arange(1, len(pca_cum) + 1), pca_cum, "o-", color="crimson")
    axes[0].set_title("PCA – variance explained")
    axes[0].set_xlabel("Component")
    axes[0].set_ylabel("Variance ratio")

    axes[1].bar(np.arange(1, len(svd_ratio) + 1), svd_ratio, color="seagreen")
    axes[1].plot(np.arange(1, len(svd_cum) + 1), svd_cum, "o-", color="crimson")
    axes[1].set_title("SVD – variance explained")
    axes[1].set_xlabel("Component")

    for ax in axes:
        ax.set_ylim(0, 1.05)
    fig.suptitle("PCA vs SVD: variance comparison", y=1.02)
    fig.tight_layout()
    _finalize(fig, save_path, show)
    return fig


def plot_2d_scatter(
    Z: np.ndarray,
    labels: Optional[np.ndarray] = None,
    title: str = "2D projection",
    xlabel: str = "Component 1",
    ylabel: str = "Component 2",
    palette: str = "viridis",
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """Scatter plot in a 2-component space, coloured by ``labels``."""
    if Z.shape[1] < 2:
        raise ValueError("Need at least 2 columns to plot in 2D.")
    fig, ax = plt.subplots(figsize=(8, 6))
    if labels is None:
        ax.scatter(Z[:, 0], Z[:, 1], s=18, alpha=0.75)
    else:
        sns.scatterplot(
            x=Z[:, 0],
            y=Z[:, 1],
            hue=labels,
            palette=palette,
            ax=ax,
            s=22,
            alpha=0.8,
            edgecolor="none",
        )
        ax.legend(title="label", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    _finalize(fig, save_path, show)
    return fig


def plot_3d_scatter(
    Z: np.ndarray,
    labels: Optional[np.ndarray] = None,
    title: str = "3D projection",
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """3D scatter of the first three components."""
    if Z.shape[1] < 3:
        raise ValueError("Need at least 3 columns to plot in 3D.")
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    if labels is None:
        ax.scatter(Z[:, 0], Z[:, 1], Z[:, 2], s=14, alpha=0.7)
    else:
        unique = np.unique(labels)
        cmap = sns.color_palette("viridis", n_colors=len(unique))
        for color, lab in zip(cmap, unique):
            mask = labels == lab
            ax.scatter(
                Z[mask, 0],
                Z[mask, 1],
                Z[mask, 2],
                s=14,
                alpha=0.75,
                color=color,
                label=str(lab),
            )
        ax.legend(title="label", loc="upper left", fontsize=8)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title(title)
    fig.tight_layout()
    _finalize(fig, save_path, show)
    return fig


def plot_clusters_2d(
    Z: np.ndarray,
    labels: np.ndarray,
    centroids: Optional[np.ndarray] = None,
    title: str = "K-means clusters (2D projection)",
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """Scatter plot of K-means clusters with centroid markers."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        x=Z[:, 0],
        y=Z[:, 1],
        hue=labels,
        palette="tab10",
        ax=ax,
        s=22,
        alpha=0.8,
        edgecolor="none",
    )
    if centroids is not None and centroids.shape[1] >= 2:
        ax.scatter(
            centroids[:, 0],
            centroids[:, 1],
            s=180,
            marker="X",
            color="black",
            edgecolor="white",
            linewidth=1.5,
            label="Centroid",
        )
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_title(title)
    ax.legend(title="cluster", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    fig.tight_layout()
    _finalize(fig, save_path, show)
    return fig


def plot_reconstruction_error(
    component_counts: Sequence[int],
    pca_errors: Sequence[float],
    svd_errors: Sequence[float],
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """Reconstruction-error 'learning curve' as a function of #components."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(component_counts, pca_errors, "o-", label="PCA", color="steelblue")
    ax.plot(component_counts, svd_errors, "s--", label="SVD (centered)", color="seagreen")
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Reconstruction MSE")
    ax.set_title("Reconstruction error vs. components retained")
    ax.legend()
    fig.tight_layout()
    _finalize(fig, save_path, show)
    return fig


def plot_subset_comparison(
    projections: dict,
    labels: dict,
    title: str = "PCA projections across data subsets",
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """Side-by-side scatter plots for several data subsets.

    Parameters
    ----------
    projections : dict[str, np.ndarray]
        Mapping from subset name to its 2D projection.
    labels : dict[str, np.ndarray]
        Mapping from subset name to per-row labels for colouring.
    """
    names = list(projections.keys())
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5), sharey=False)
    if n == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        Z = projections[name]
        sns.scatterplot(
            x=Z[:, 0],
            y=Z[:, 1],
            hue=labels[name],
            palette="viridis",
            ax=ax,
            s=18,
            alpha=0.8,
            edgecolor="none",
            legend="brief",
        )
        ax.set_title(name)
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    _finalize(fig, save_path, show)
    return fig


def plot_method_comparison(
    Z_left: np.ndarray,
    Z_right: np.ndarray,
    labels: Optional[np.ndarray] = None,
    titles: tuple = ("PCA (linear)", "t-SNE (non-linear)"),
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """Side-by-side scatter for two reduction methods (e.g. PCA vs t-SNE)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, Z, title in zip(axes, (Z_left, Z_right), titles):
        if labels is None:
            ax.scatter(Z[:, 0], Z[:, 1], s=14, alpha=0.7)
        else:
            sns.scatterplot(
                x=Z[:, 0],
                y=Z[:, 1],
                hue=labels,
                palette="viridis",
                ax=ax,
                s=18,
                alpha=0.85,
                edgecolor="none",
            )
        ax.set_title(title)
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
    fig.tight_layout()
    _finalize(fig, save_path, show)
    return fig


def plot_component_heatmap(
    components: np.ndarray,
    feature_names: Iterable[str],
    title: str = "Component loadings",
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """Heatmap of how each original feature loads into each component."""
    feature_names = list(feature_names)
    n_components = components.shape[0]
    fig, ax = plt.subplots(figsize=(max(8, n_components * 0.9), 5))
    sns.heatmap(
        components,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        xticklabels=feature_names,
        yticklabels=[f"PC{i+1}" for i in range(n_components)],
        ax=ax,
        cbar_kws={"label": "loading"},
    )
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    _finalize(fig, save_path, show)
    return fig
