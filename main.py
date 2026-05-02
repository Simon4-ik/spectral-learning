"""End-to-end runner for the spectral-learning project.

Pipeline:
    1.  Load the Wine Quality dataset (red + white).
    2.  Clean and standardize the feature matrix.
    3.  Fit PCA and SVD from scratch.
    4.  Justify ``k`` via the cumulative-variance threshold.
    5.  Print a latent-component narrative.
    6.  Cluster the reduced representations with K-means.
    7.  Run a per-subset comparison (red vs. white).
    8.  Optionally compare against t-SNE (--tsne).
    9.  Save plots to ``outputs/`` for the cross-functional team.

Run with:
    python main.py                      # default settings
    python main.py --variant red        # red-only subset
    python main.py --variance 0.90      # k chosen for 90% variance
    python main.py --tsne               # add a non-linear comparison
    python main.py --no-show            # save figures without opening windows
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

from models import PCAFromScratch, SVDFromScratch
from utils import (
    evaluate_clustering,
    load_wine_quality,
    plot_2d_scatter,
    plot_3d_scatter,
    plot_clusters_2d,
    plot_component_heatmap,
    plot_cumulative_variance,
    plot_method_comparison,
    plot_reconstruction_error,
    plot_subset_comparison,
    plot_variance_comparison,
    preprocess_features,
    run_kmeans,
    select_k_by_variance,
    standardize,
    top_feature_contributors,
)


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Spectral learning workflow.")
    p.add_argument(
        "--variant",
        choices=("red", "white", "both"),
        default="both",
        help="Which Wine Quality subset to analyse.",
    )
    p.add_argument(
        "--n-components",
        type=int,
        default=None,
        help=(
            "Components to retain.  Defaults to the smallest k that meets "
            "--variance."
        ),
    )
    p.add_argument(
        "--variance",
        type=float,
        default=0.95,
        help="Cumulative variance target for auto k-selection (default 0.95).",
    )
    p.add_argument(
        "--n-clusters",
        type=int,
        default=3,
        help="Number of clusters for K-means.",
    )
    p.add_argument(
        "--tsne",
        action="store_true",
        help="Also produce a t-SNE projection for non-linear comparison.",
    )
    p.add_argument(
        "--no-show",
        action="store_true",
        help="Save figures but skip interactive display.",
    )
    return p.parse_args()


def print_component_narrative(model_name: str, components, feature_names) -> None:
    """Pretty-print the most influential features for each axis."""
    rankings = top_feature_contributors(components, feature_names, top_n=3)
    print(f"\nLatent-component analysis – {model_name}")
    for i, ranking in enumerate(rankings, start=1):
        joined = ", ".join(f"{name} ({load:+.2f})" for name, load in ranking)
        print(f"  PC{i}: {joined}")


def run_subset_comparison(
    df,
    feature_names,
    output_path: Path,
    show: bool,
    n_components: int = 2,
) -> None:
    """Fit PCA separately on red and white wines and plot side-by-side."""
    if "wine_type" not in df.columns or df["wine_type"].nunique() < 2:
        return

    projections, labels = {}, {}
    for variant in ("red", "white"):
        subset = df[df["wine_type"] == variant]
        if subset.empty:
            continue
        X_sub, y_sub, _, _ = preprocess_features(subset, feature_columns=feature_names)
        if X_sub.shape[0] < 3:
            continue
        X_sub_std, _, _ = standardize(X_sub, with_std=True)
        pca_sub = PCAFromScratch(n_components=n_components).fit(X_sub_std)
        projections[f"{variant.capitalize()} wine"] = pca_sub.transform(X_sub_std)
        labels[f"{variant.capitalize()} wine"] = y_sub

    if projections:
        plot_subset_comparison(
            projections,
            labels,
            title="PCA projections for red vs. white wines (coloured by quality)",
            save_path=output_path,
            show=show,
        )


def run_tsne_comparison(
    X_std: np.ndarray,
    Z_pca: np.ndarray,
    y: np.ndarray,
    output_path: Path,
    show: bool,
) -> None:
    """Optional non-linear (t-SNE) comparison; only imports sklearn lazily."""
    try:
        from sklearn.manifold import TSNE  # local import keeps the dep optional
    except ImportError:
        print("  [tsne] sklearn.manifold.TSNE unavailable; skipping.")
        return

    print("  [tsne] fitting t-SNE (this can take a moment)...")
    n_samples = X_std.shape[0]
    perplexity = float(min(30, max(5, n_samples // 50)))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=42,
    )
    Z_tsne = tsne.fit_transform(X_std)
    plot_method_comparison(
        Z_pca[:, :2],
        Z_tsne,
        labels=y,
        titles=("PCA (linear, 2 components)", f"t-SNE (perplexity={perplexity:.0f})"),
        save_path=output_path,
        show=show,
    )


def resolve_k(args, total_components: int, full_ratio: np.ndarray) -> int:
    """Apply auto-selection if --n-components was not supplied."""
    if args.n_components is None:
        k = select_k_by_variance(full_ratio, threshold=args.variance)
        print(
            f"  auto-selected n_components = {k} (smallest k reaching "
            f"{args.variance:.0%} cumulative variance)"
        )
    else:
        k = min(args.n_components, total_components)
        if k != args.n_components:
            print(
                f"  requested n_components={args.n_components} clipped to {k} "
                "(matrix rank limit)."
            )
    return k


def main() -> None:
    args = parse_args()
    show = not args.no_show
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ Load
    print(f"Loading wine-quality dataset (variant='{args.variant}')...")
    df = load_wine_quality(variant=args.variant)
    X_raw, y, feature_names, df_clean = preprocess_features(df)
    print(
        f"  shape after cleaning: {X_raw.shape}, target range: "
        f"{int(y.min())}–{int(y.max())}"
    )

    # ------------------------------------------------------------ Standardize
    X_std, _, _ = standardize(X_raw, with_std=True)

    # ----------------------------------------------- Full-rank fit (for stats)
    print("Fitting PCA from scratch (full rank)...")
    pca_full = PCAFromScratch(n_components=None).fit(X_std)
    full_ratio_pca = pca_full.full_variance_ratio()

    print("Fitting SVD from scratch (full rank)...")
    svd_full = SVDFromScratch(n_components=None, center=True).fit(X_std)
    full_ratio_svd = svd_full.full_variance_ratio()

    # ----------------------------------------------------------- Pick k
    print("\nChoosing number of components...")
    k = resolve_k(args, X_std.shape[1], full_ratio_pca)

    # ---------------------------------------------------- Truncated fit + project
    pca = PCAFromScratch(n_components=k).fit(X_std)
    Z_pca = pca.transform(X_std)
    svd = SVDFromScratch(n_components=k, center=True).fit(X_std)
    Z_svd = svd.transform(X_std)

    # ---------------------------------------------------------- Variance log
    print("\nVariance explained (top components):")
    print("  PC | PCA ratio | PCA cum | SVD ratio | SVD cum")
    for i in range(k):
        print(
            f"  {i+1:>2} |   {pca.explained_variance_ratio_[i]:.4f}  | "
            f" {pca.cumulative_variance_ratio_[i]:.4f}  |   "
            f"{svd.explained_variance_ratio_[i]:.4f}  |  "
            f"{svd.cumulative_variance_ratio_[i]:.4f}"
        )

    # ------------------------------------- Latent-component narrative (#17)
    print_component_narrative("PCA", pca.components_, feature_names)
    print_component_narrative("SVD", svd.components_, feature_names)

    # -------------------------------------------------------- Variance plots
    plot_cumulative_variance(
        full_ratio_pca,
        title="PCA – cumulative explained variance",
        threshold=args.variance,
        save_path=OUTPUT_DIR / "pca_cumulative_variance.png",
        show=show,
    )
    plot_cumulative_variance(
        full_ratio_svd,
        title="SVD – cumulative explained variance",
        threshold=args.variance,
        save_path=OUTPUT_DIR / "svd_cumulative_variance.png",
        show=show,
    )
    plot_variance_comparison(
        full_ratio_pca,
        full_ratio_svd,
        save_path=OUTPUT_DIR / "variance_comparison.png",
        show=show,
    )

    # -------------------------------- Reconstruction "learning curve"
    component_counts = list(range(1, X_std.shape[1] + 1))
    pca_errors, svd_errors = [], []
    for ki in component_counts:
        pca_errors.append(
            PCAFromScratch(n_components=ki).fit(X_std).reconstruction_error(X_std)
        )
        svd_errors.append(
            SVDFromScratch(n_components=ki, center=True)
            .fit(X_std)
            .reconstruction_error(X_std)
        )
    plot_reconstruction_error(
        component_counts,
        pca_errors,
        svd_errors,
        save_path=OUTPUT_DIR / "reconstruction_error.png",
        show=show,
    )

    # ---------------------------------------------------- Component heatmaps
    plot_component_heatmap(
        pca.components_,
        feature_names,
        title="PCA component loadings",
        save_path=OUTPUT_DIR / "pca_loadings.png",
        show=show,
    )
    plot_component_heatmap(
        svd.components_,
        feature_names,
        title="SVD component loadings",
        save_path=OUTPUT_DIR / "svd_loadings.png",
        show=show,
    )

    # ------------------------------------------------------------ Clustering
    print(f"\nClustering with K-means (k={args.n_clusters}) on PCA / SVD spaces...")
    pca_cluster = run_kmeans(Z_pca, n_clusters=args.n_clusters)
    svd_cluster = run_kmeans(Z_svd, n_clusters=args.n_clusters)
    raw_cluster = run_kmeans(X_std, n_clusters=args.n_clusters)

    raw_metrics = evaluate_clustering(X_std, raw_cluster["labels"], y_true=y)
    pca_metrics = evaluate_clustering(Z_pca, pca_cluster["labels"], y_true=y)
    svd_metrics = evaluate_clustering(Z_svd, svd_cluster["labels"], y_true=y)

    print("\nClustering quality (higher silhouette/CH = better, lower DB = better):")
    for name, metrics in [
        ("Raw (standardized)", raw_metrics),
        ("PCA-reduced", pca_metrics),
        ("SVD-reduced", svd_metrics),
    ]:
        print(
            f"  {name:<20} silhouette={metrics['silhouette']:.3f}  "
            f"CH={metrics['calinski_harabasz']:.1f}  "
            f"DB={metrics['davies_bouldin']:.3f}  "
            f"ARI={metrics.get('adjusted_rand', float('nan')):.3f}"
        )

    # ------------------------------------------------------------ 2D / 3D plots
    plot_2d_scatter(
        Z_pca,
        labels=y,
        title="PCA projection coloured by quality",
        save_path=OUTPUT_DIR / "pca_2d_quality.png",
        show=show,
    )
    plot_2d_scatter(
        Z_svd,
        labels=y,
        title="SVD projection coloured by quality",
        save_path=OUTPUT_DIR / "svd_2d_quality.png",
        show=show,
    )
    plot_clusters_2d(
        Z_pca,
        pca_cluster["labels"],
        centroids=pca_cluster["centroids"],
        title="K-means clusters in PCA space",
        save_path=OUTPUT_DIR / "pca_clusters_2d.png",
        show=show,
    )
    plot_clusters_2d(
        Z_svd,
        svd_cluster["labels"],
        centroids=svd_cluster["centroids"],
        title="K-means clusters in SVD space",
        save_path=OUTPUT_DIR / "svd_clusters_2d.png",
        show=show,
    )

    if k >= 3:
        plot_3d_scatter(
            Z_pca,
            labels=pca_cluster["labels"],
            title="K-means clusters in 3D PCA space",
            save_path=OUTPUT_DIR / "pca_clusters_3d.png",
            show=show,
        )

    # If we loaded both wine types, also visualise the natural red/white split.
    if "wine_type" in df_clean.columns and df_clean["wine_type"].nunique() == 2:
        wine_type = df_clean["wine_type"].to_numpy()
        plot_2d_scatter(
            Z_pca,
            labels=wine_type,
            title="PCA projection coloured by wine type",
            palette="Set1",
            save_path=OUTPUT_DIR / "pca_2d_wine_type.png",
            show=show,
        )

    # ----------------------------------------- Subset comparison (#21)
    print("\nProducing red-vs-white subset comparison...")
    run_subset_comparison(
        df,
        feature_names,
        output_path=OUTPUT_DIR / "subset_comparison.png",
        show=show,
    )

    # ----------------------------------- Optional non-linear (t-SNE) view (#23)
    if args.tsne:
        print("\nRunning optional t-SNE comparison...")
        run_tsne_comparison(
            X_std,
            Z_pca,
            y,
            output_path=OUTPUT_DIR / "pca_vs_tsne.png",
            show=show,
        )

    # ----------------------------------------------------------- Sanity check
    diff = float(np.mean(np.abs(np.abs(Z_pca) - np.abs(Z_svd))))
    print(
        f"\nMean abs |PCA| vs |SVD| component difference: {diff:.6f} "
        "(should be ~0 since SVD is centred)."
    )

    print(f"\nFigures saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
