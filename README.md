# Spectral Learning – PCA & SVD from Scratch

A hands-on study of **spectral methods in machine learning** built around the
[Wine Quality](https://archive.ics.uci.edu/ml/datasets/wine+quality) dataset
(Cortez et al., 2009). The project implements **Principal Component Analysis
(PCA)** and **Truncated Singular Value Decomposition (SVD)** from the ground
up, then uses the reduced representations to cluster wines and compare the two
techniques side by side.

## Why this exists

Imagine a junior data scientist handed a noisy, high-dimensional dataset from
a new product launch and told to *"reduce the complexity but keep what
matters"*. That is exactly the workflow this repo demonstrates:

1. **Load and clean** the raw measurements.
2. **Decompose** them with two different spectral techniques implemented by
   hand.
3. **Quantify** how much information each component captures.
4. **Cluster** the reduced data and inspect the results visually.
5. **Communicate** findings with reusable plots that a marketing or business
   audience can read at a glance.

## What "from scratch" means here

| Allowed                                                          | Not allowed                  |
|------------------------------------------------------------------|------------------------------|
| `numpy` for matrix algebra                                       | `sklearn.decomposition.PCA`  |
| `numpy.linalg.eig` for eigendecomposition                        | `sklearn.decomposition.TruncatedSVD` |
| `numpy.linalg.svd` for singular-value decomposition              | `scipy.sparse.linalg.svds`   |
| `scikit-learn` *only* for K-means and clustering metrics         |                              |
| `matplotlib` and `seaborn` for visualization                     |                              |

Centering, covariance computation, eigenvalue sorting, component selection,
projection, reconstruction, and all variance accounting are implemented
explicitly in [`models/pca_model.py`](models/pca_model.py) and
[`models/svd_model.py`](models/svd_model.py).

## Project structure

```
spectral-learning/
├── data/
│   ├── winequality-red.csv
│   ├── winequality-white.csv
│   └── winequality.names
├── docs/
│   └── METHODS.md           # Math + algorithm walkthrough
├── models/
│   ├── __init__.py
│   ├── pca_model.py         # PCA via covariance + numpy.linalg.eig
│   └── svd_model.py         # Truncated SVD via numpy.linalg.svd
├── utils/
│   ├── __init__.py
│   ├── data_loader.py       # Load and preprocess Wine Quality CSVs
│   ├── matrix_operations.py # Centering, covariance, eigen-sorting, k-selection, contributors
│   ├── clustering.py        # K-means + clustering metrics
│   └── visualization.py     # 2D/3D scatter, variance, heatmap, learning-curve, subset/method comparison
├── outputs/                 # Generated figures (created on first run)
├── main.py                  # End-to-end pipeline
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Tested with Python 3.10+.

## Usage

Run the full pipeline (loads data, fits PCA & SVD, clusters, saves plots to
`outputs/`):

```bash
python main.py
```

Useful flags:

```bash
python main.py --variant red          # red wines only
python main.py --variant white        # white wines only
python main.py --n-components 4       # force k = 4
python main.py --variance 0.90        # auto-pick smallest k reaching 90% variance
python main.py --n-clusters 5         # use 5 K-means clusters
python main.py --tsne                 # add a non-linear t-SNE comparison plot
python main.py --no-show              # save figures without displaying
```

If `--n-components` is omitted, the pipeline picks the smallest `k` whose
cumulative variance reaches `--variance` (default 95%) and prints the chosen
value with its justification.

### Programmatic use

```python
from utils import load_wine_quality, preprocess_features, standardize
from models import PCAFromScratch, SVDFromScratch

df = load_wine_quality(variant="both")
X, y, features, df_clean = preprocess_features(df)
X_std, _, _ = standardize(X, with_std=True)

pca = PCAFromScratch(n_components=3).fit(X_std)
print(pca.cumulative_variance_ratio_)
Z_pca = pca.transform(X_std)

svd = SVDFromScratch(n_components=3, center=True).fit(X_std)
Z_svd = svd.transform(X_std)
```

## What the pipeline produces

`main.py` writes the following figures to `outputs/`:

| File                          | Purpose                                              |
|-------------------------------|------------------------------------------------------|
| `pca_cumulative_variance.png` | Per-component + cumulative variance for PCA         |
| `svd_cumulative_variance.png` | Same, for SVD                                        |
| `variance_comparison.png`     | PCA vs SVD variance side-by-side                     |
| `reconstruction_error.png`    | "Learning curve": MSE vs. number of components       |
| `pca_loadings.png` / `svd_loadings.png` | Heatmap of feature loadings              |
| `pca_2d_quality.png` / `svd_2d_quality.png` | 2D projection coloured by quality      |
| `pca_clusters_2d.png` / `svd_clusters_2d.png` | K-means clusters with centroids       |
| `pca_clusters_3d.png`         | 3D scatter of clusters in PCA space                 |
| `pca_2d_wine_type.png`        | Red-vs-white separation in PCA space (when both)    |
| `subset_comparison.png`       | Red-only vs. white-only PCA scatters side-by-side   |
| `pca_vs_tsne.png`             | (When `--tsne`) PCA next to a t-SNE projection      |

The console summary reports per-component variance ratios and clustering
metrics (silhouette, Calinski-Harabasz, Davies-Bouldin, Adjusted Rand Index
against the quality labels).

## Notes on theory

A full mathematical walkthrough lives in [`docs/METHODS.md`](docs/METHODS.md).
Quick summary:

- **PCA** finds an orthogonal basis that maximises variance. We compute it
  via the eigendecomposition of the sample covariance matrix:
  `cov(X) = (1/(n-1)) · Xcᵀ Xc`.
- **SVD** factorises `X = U Σ Vᵀ` directly. With mean-centered inputs the top
  rows of `Vᵀ` coincide with the top eigenvectors of the covariance matrix
  (up to a sign), so PCA and centered SVD produce essentially the same
  projection. This is verified at the end of the pipeline.
- **Variance ratio** for SVD is computed from singular values:
  `σ_i² / Σ σ²`. For PCA it comes from eigenvalues directly.

### Choosing `k` and preventing overfitting

PCA/SVD are unsupervised, so they do not overfit *labels* — but choosing too
many components defeats the point of dimensionality reduction, and choosing
too few discards signal. The pipeline addresses this with three tools:

1. **Auto-`k` selection.** `select_k_by_variance(ratios, threshold)` picks
   the smallest number of components whose cumulative variance reaches the
   target (default 95%). The chosen `k` is logged with its justification.
2. **Implicit regularization via truncation.** Discarding small-eigenvalue
   directions removes the noisiest axes — this is the same idea that drives
   spectral / Tikhonov regularization. `--variance 0.90` is therefore more
   regularised than `--variance 0.99`.
3. **Reconstruction-error elbow.** `outputs/reconstruction_error.png` plots
   MSE against `k` for both PCA and SVD; the elbow is a visual sanity check
   on the variance-threshold result. For a stricter test, you can hold out a
   subset, fit on the remainder, and compute reconstruction MSE on the held
   out rows.

For downstream supervised tasks, the safest knob is to cross-validate over
`k` on the downstream metric (e.g. classification accuracy) rather than only
trusting variance retention.

## Extensions (optional)

- Plug the same `transform()` output into a non-linear method like t-SNE or
  UMAP to compare manifold structure with linear projections.
- Apply the SVD class to image-compression or signal-processing matrices —
  the API is unchanged.
- Try `center=False` on `SVDFromScratch` to study TruncatedSVD-style behaviour
  on non-centered (e.g., sparse) inputs.

## License & data citation

Wine Quality dataset © Cortez, Cerdeira, Almeida, Matos and Reis, 2009.
> P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. *Modeling wine
> preferences by data mining from physicochemical properties.* Decision
> Support Systems, 47(4):547-553, 2009.
