"""Data loading and preprocessing utilities for the Wine Quality dataset."""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FEATURE_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "ph",
    "sulphates",
    "alcohol",
]


def load_wine_quality(
    variant: str = "both",
    data_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Load the Wine Quality dataset from local CSV files.

    Parameters
    ----------
    variant : {"red", "white", "both"}
        Which subset to load. "both" concatenates the two and adds a
        ``wine_type`` column ("red" / "white").
    data_dir : Path, optional
        Override the default ``data/`` directory.

    Returns
    -------
    pd.DataFrame
        DataFrame with the 11 physicochemical columns plus ``quality`` and
        (when applicable) ``wine_type``.
    """
    data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    variant = variant.lower()
    files = {
        "red": data_dir / "winequality-red.csv",
        "white": data_dir / "winequality-white.csv",
    }

    if variant in files:
        df = _read_csv(files[variant])
        df["wine_type"] = variant
        return df

    if variant == "both":
        red = _read_csv(files["red"])
        red["wine_type"] = "red"
        white = _read_csv(files["white"])
        white["wine_type"] = "white"
        return pd.concat([red, white], ignore_index=True)

    raise ValueError(f"Unknown variant '{variant}'. Use 'red', 'white', or 'both'.")


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Expected CSV at {path}")
    df = pd.read_csv(path, sep=";")
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def preprocess_features(
    df: pd.DataFrame,
    feature_columns: Optional[list] = None,
    target_column: str = "quality",
) -> Tuple[np.ndarray, np.ndarray, list, pd.DataFrame]:
    """Clean and extract features and target as NumPy arrays.

    Steps:
      1. Drop rows containing NaN values in selected columns.
      2. Drop exact duplicate rows (common in the white-wine file).
      3. Coerce features to float64 for numerical stability.

    Parameters
    ----------
    df : pd.DataFrame
        Source dataframe (e.g. from ``load_wine_quality``).
    feature_columns : list of str, optional
        Feature column names. Defaults to the 11 physicochemical columns.
    target_column : str
        Target column name (default ``"quality"``).

    Returns
    -------
    X : np.ndarray of shape (n_samples, n_features)
    y : np.ndarray of shape (n_samples,)
    feature_columns : list of str
    cleaned : pd.DataFrame
        The deduplicated / NaN-free DataFrame.  All rows align with ``X``
        and ``y``; auxiliary columns (e.g. ``wine_type``) are preserved so
        downstream code can colour plots without re-aligning indices.
    """
    if feature_columns is None:
        feature_columns = [c for c in FEATURE_COLUMNS if c in df.columns]

    missing = [c for c in feature_columns + [target_column] if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    keep = list(df.columns)  # preserve auxiliary columns like wine_type
    cleaned = df[keep].copy()
    cleaned = cleaned.dropna(subset=feature_columns + [target_column])
    cleaned = cleaned.drop_duplicates(
        subset=feature_columns + [target_column]
    ).reset_index(drop=True)

    X = cleaned[feature_columns].to_numpy(dtype=np.float64)
    y = cleaned[target_column].to_numpy()
    return X, y, feature_columns, cleaned
