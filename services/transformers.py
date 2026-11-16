"""Custom scikit-learn transformers for leakage-free ML preprocessing pipelines.

Separated into its own importable module so joblib-serialized pipelines can be
unpickled cleanly and standalone Python scripts mirror exact behavior.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


# Cleans numeric strings (currency symbols, commas, percent signs) into float64
# values inside a scikit-learn Pipeline so test/new data transforms identically.
class NumericStringParser(BaseEstimator, TransformerMixin):
    """Parse formatted numeric text columns into float64 values."""

    # Learns no parameters from data; returns self for scikit-learn compatibility.
    def fit(self, X: Any, y: Any = None) -> "NumericStringParser":
        """Fit is a no-op because string-to-float parsing is stateless."""
        return self

    # Converts string cells into numeric floats while coercing unparseable entries to NaN.
    def transform(self, X: Any) -> np.ndarray:
        """Strip formatting symbols and convert column values to float64."""
        df = pd.DataFrame(X).copy()
        for col in df.columns:
            cleaned = (
                df[col]
                .astype(str)
                .str.strip()
                .replace({"nan": np.nan, "None": np.nan, "": np.nan, "<NA>": np.nan})
                .str.replace(",", "", regex=False)
                .str.replace(r"^[$€£¥₹\s]+", "", regex=True)
                .str.replace(r"[%\s]+$", "", regex=True)
            )
            df[col] = pd.to_numeric(cleaned, errors="coerce")
        return df.to_numpy(dtype=np.float64)

    # Preserves original feature names for ColumnTransformer get_feature_names_out.
    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return unchanged feature names after numeric parsing."""
        return np.asarray(input_features, dtype=object)


# Caps extreme numeric values using Q1 - 1.5*IQR and Q3 + 1.5*IQR bounds learned
# strictly from the training split to prevent data leakage.
class IQRCapper(BaseEstimator, TransformerMixin):
    """Winsorize numeric features to IQR fences learned on training data."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    # Computes lower and upper IQR bounds from training values only.
    def fit(self, X: Any, y: Any = None) -> "IQRCapper":
        """Learn per-column lower and upper IQR bounds from training data."""
        arr = np.asarray(X, dtype=np.float64)
        self.lower_bounds_: list[float] = []
        self.upper_bounds_: list[float] = []
        for idx in range(arr.shape[1]):
            col = arr[:, idx]
            valid = col[~np.isnan(col)]
            if len(valid) == 0:
                self.lower_bounds_.append(-np.inf)
                self.upper_bounds_.append(np.inf)
            else:
                q1 = float(np.percentile(valid, 25))
                q3 = float(np.percentile(valid, 75))
                iqr = q3 - q1
                if iqr > 0:
                    self.lower_bounds_.append(q1 - self.factor * iqr)
                    self.upper_bounds_.append(q3 + self.factor * iqr)
                else:
                    self.lower_bounds_.append(-np.inf)
                    self.upper_bounds_.append(np.inf)
        return self

    # Clips values outside the learned training fences without removing rows.
    def transform(self, X: Any) -> np.ndarray:
        """Clip values to the IQR bounds learned during fit."""
        arr = np.asarray(X, dtype=np.float64).copy()
        for idx in range(arr.shape[1]):
            arr[:, idx] = np.clip(
                arr[:, idx], self.lower_bounds_[idx], self.upper_bounds_[idx]
            )
        return arr

    # Preserves input feature names for downstream ColumnTransformer steps.
    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return unchanged feature names after IQR capping."""
        return np.asarray(input_features, dtype=object)


# Applies safe log1p transformation after shifting negative values if unseen data
# falls below zero so log transformations never emit NaN or runtime errors.
class SafeLog1pTransformer(BaseEstimator, TransformerMixin):
    """Apply log1p safely with a training-learned shift if needed."""

    # Learns minimum training value so log1p remains defined even near zero.
    def fit(self, X: Any, y: Any = None) -> "SafeLog1pTransformer":
        """Determine non-negative shift offset from training data."""
        arr = np.asarray(X, dtype=np.float64)
        self.shifts_: list[float] = []
        for idx in range(arr.shape[1]):
            col = arr[:, idx]
            valid = col[np.isfinite(col)]
            min_val = float(np.min(valid)) if len(valid) > 0 else 0.0
            self.shifts_.append(-min_val if min_val < 0 else 0.0)
        return self

    # Transforms values with log1p(clip(x + shift, 0, inf)) for numerical stability.
    def transform(self, X: Any) -> np.ndarray:
        """Apply shifted log1p transformation to input array."""
        arr = np.asarray(X, dtype=np.float64).copy()
        for idx in range(arr.shape[1]):
            shifted = np.maximum(arr[:, idx] + self.shifts_[idx], 0.0)
            arr[:, idx] = np.log1p(shifted)
        return arr

    # Preserves input feature names for ColumnTransformer output naming.
    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return unchanged feature names after log1p transform."""
        return np.asarray(input_features, dtype=object)


# Encodes high-cardinality categorical features using normalized category
# frequencies learned strictly from the training split.
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Map categorical labels to training-set relative frequencies."""

    # Counts category frequencies in training data and stores lookup dictionaries.
    def fit(self, X: Any, y: Any = None) -> "FrequencyEncoder":
        """Learn normalized frequency map for each categorical column."""
        df = pd.DataFrame(X).astype(str)
        self.freq_maps_: list[dict[str, float]] = []
        for col in df.columns:
            counts = df[col].value_counts(normalize=True)
            self.freq_maps_.append({str(k): float(v) for k, v in counts.items()})
        return self

    # Replaces categories with learned frequencies, defaulting unseen labels to 0.0.
    def transform(self, X: Any) -> np.ndarray:
        """Transform categorical labels to learned training frequencies."""
        df = pd.DataFrame(X).astype(str)
        out = np.zeros((len(df), df.shape[1]), dtype=np.float64)
        for idx, col in enumerate(df.columns):
            mapping = self.freq_maps_[idx]
            out[:, idx] = df[col].map(lambda val: mapping.get(str(val), 0.0)).to_numpy()
        return out

    # Preserves input feature names for ColumnTransformer output naming.
    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return unchanged feature names after frequency encoding."""
        return np.asarray(input_features, dtype=object)


# Encodes high-cardinality categories using smoothed training-split target means,
# falling back cleanly for binary/numeric targets and avoiding arbitrary order bias.
class TargetMeanEncoder(BaseEstimator, TransformerMixin):
    """Smoothed target mean encoder fit strictly on training data."""

    def __init__(self, smoothing: float = 10.0) -> None:
        self.smoothing = smoothing

    # Learns smoothed per-category target statistics from X_train and y_train.
    def fit(self, X: Any, y: Any = None) -> "TargetMeanEncoder":
        """Compute smoothed target statistics per category on training data."""
        df = pd.DataFrame(X).astype(str)
        if y is None:
            self.global_mean_ = 0.0
            self.target_maps_ = [{} for _ in df.columns]
            return self

        y_series = pd.Series(y).reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(y_series) and not pd.api.types.is_bool_dtype(y_series):
            y_numeric = pd.to_numeric(y_series, errors="coerce").fillna(0.0)
        else:
            # Deterministic sorted mapping for non-numeric targets (binary: 0/1; multiclass: positive-class indicator vs majority).
            unique_labels = sorted(y_series.dropna().astype(str).unique().tolist())
            if len(unique_labels) <= 2:
                label_to_num = {lbl: float(i) for i, lbl in enumerate(unique_labels)}
                y_numeric = y_series.astype(str).map(label_to_num).fillna(0.0)
            else:
                majority = str(y_series.astype(str).mode().iloc[0])
                y_numeric = (y_series.astype(str) != majority).astype(np.float64)

        self.global_mean_ = float(y_numeric.mean()) if len(y_numeric) > 0 else 0.0
        self.target_maps_: list[dict[str, float]] = []

        for col in df.columns:
            temp = pd.DataFrame({"cat": df[col].values, "y": y_numeric.values})
            stats = temp.groupby("cat")["y"].agg(["count", "mean"])
            smoothed = (
                stats["count"] * stats["mean"] + self.smoothing * self.global_mean_
            ) / (stats["count"] + self.smoothing)
            self.target_maps_.append({str(k): float(v) for k, v in smoothed.items()})
        return self

    # Maps categories to smoothed target means, using global mean for unseen labels.
    def transform(self, X: Any) -> np.ndarray:
        """Map categories to learned smoothed target means."""
        df = pd.DataFrame(X).astype(str)
        out = np.zeros((len(df), df.shape[1]), dtype=np.float64)
        for idx, col in enumerate(df.columns):
            mapping = self.target_maps_[idx]
            out[:, idx] = (
                df[col]
                .map(lambda val: mapping.get(str(val), self.global_mean_))
                .to_numpy()
            )
        return out

    # Preserves input feature names for ColumnTransformer output naming.
    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return unchanged feature names after target encoding."""
        return np.asarray(input_features, dtype=object)


# Ensures string-based categorical features contain clean string tokens (no raw NaN
# objects) before passing into OneHotEncoder, OrdinalEncoder, or FrequencyEncoder.
class StringCoercer(BaseEstimator, TransformerMixin):
    """Coerce object/categorical columns to uniform strings for scikit-learn encoders."""

    # Fit is stateless for string coercion.
    def fit(self, X: Any, y: Any = None) -> "StringCoercer":
        """Fit is a no-op for string normalization."""
        return self

    # Converts all values to stripped strings while preserving explicit missing token.
    def transform(self, X: Any) -> np.ndarray:
        """Convert matrix entries to clean string tokens."""
        df = pd.DataFrame(X).copy()
        for col in df.columns:
            df[col] = df[col].where(df[col].notna(), "__MISSING__").astype(str)
        return df.to_numpy(dtype=object)

    # Preserves input feature names for ColumnTransformer output naming.
    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return unchanged feature names after string coercion."""
        return np.asarray(input_features, dtype=object)


# Builds a binary missingness indicator column alongside imputed columns whenever
# moderate missingness (5-40%) is flagged.
class MissingFlagAppendingImputer(BaseEstimator, TransformerMixin):
    """Emit indicator flags for missing values before downstream imputation."""

    # Fit stores no learned parameters because missingness detection is row-wise.
    def fit(self, X: Any, y: Any = None) -> "MissingFlagAppendingImputer":
        """Fit is stateless for missingness indicator generation."""
        return self

    # Produces binary 1.0/0.0 columns indicating whether each cell was originally missing.
    def transform(self, X: Any) -> np.ndarray:
        """Return float binary matrix (1.0 where missing, 0.0 otherwise)."""
        df = pd.DataFrame(X)
        return df.isna().astype(np.float64).to_numpy()

    # Generates '<column>__is_missing' output names for transparency in cleaned CSVs.
    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return '<feature>__is_missing' names for missing indicator columns."""
        if input_features is None:
            return np.asarray(["is_missing"], dtype=object)
        return np.asarray([f"{f}__is_missing" for f in input_features], dtype=object)
