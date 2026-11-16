"""Scikit-learn preprocessing pipeline builder and executor.

Applies user-approved recommendations inside a ColumnTransformer fit strictly on
the training split to prevent data leakage, computes before/after comparisons,
and generates cleaned CSV, joblib pipeline, and standalone Python script artifacts.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

from services.profiler import build_preview, read_csv_safely, safe_float
from services.transformers import (
    FrequencyEncoder,
    IQRCapper,
    MissingFlagAppendingImputer,
    NumericStringParser,
    SafeLog1pTransformer,
    StringCoercer,
    TargetMeanEncoder,
)

logger = logging.getLogger(__name__)


# Groups accepted per-column recommendations into an execution map keyed by column
# name so each column gets an exact, ordered scikit-learn sub-pipeline.
def group_approved_actions(
    recommendations: list[dict[str, Any]],
) -> tuple[bool, set[str], dict[str, dict[str, Any]]]:
    """Extract deduplication flag, dropped columns, and per-column pipeline steps."""
    drop_duplicates = False
    dropped_columns: set[str] = set()
    column_actions: dict[str, dict[str, Any]] = {}

    for rec in recommendations:
        if rec.get("status") == "rejected" or rec.get("selected_technique") == "none":
            continue

        tech = rec["selected_technique"]
        col = rec.get("column")

        if rec["id"] == "dataset__duplicates" and tech == "drop_duplicates":
            drop_duplicates = True
            continue

        if col is None:
            continue

        if tech in {"drop_column", "drop_correlated"}:
            dropped_columns.add(col)
            continue

        entry = column_actions.setdefault(
            col,
            {
                "parse_numeric": False,
                "imputation": None,
                "add_indicator": False,
                "outliers": None,
                "skewness": None,
                "scaling": None,
                "encoding": None,
                "ordinal_categories": None,
            },
        )

        cat = rec.get("step_category")
        if cat == "type_casting" and tech == "parse_numeric":
            entry["parse_numeric"] = True
        elif cat == "imputation":
            if tech == "impute_mean":
                entry["imputation"] = "mean"
            elif tech == "impute_median":
                entry["imputation"] = "median"
            elif tech == "impute_median_indicator":
                entry["imputation"] = "median"
                entry["add_indicator"] = True
            elif tech == "impute_mode":
                entry["imputation"] = "most_frequent"
            elif tech == "impute_mode_indicator":
                entry["imputation"] = "most_frequent"
                entry["add_indicator"] = True
        elif cat == "outliers" and tech == "iqr_cap":
            entry["outliers"] = "iqr_cap"
        elif cat == "skewness":
            entry["skewness"] = tech
        elif cat == "scaling":
            entry["scaling"] = tech
        elif cat == "encoding":
            entry["encoding"] = tech
            if rec.get("extra", {}).get("categories"):
                entry["ordinal_categories"] = rec["extra"]["categories"]

    return drop_duplicates, dropped_columns, column_actions


# Builds a scikit-learn Pipeline for a single numeric column while keeping empty
# training features intact so ColumnTransformer output column counts never mismatch.
def build_numeric_subpipeline(cfg: dict[str, Any]) -> Pipeline:
    """Assemble an ordered scikit-learn Pipeline for one numeric column."""
    steps: list[tuple[str, Any]] = []

    if cfg.get("parse_numeric"):
        steps.append(("parse_numeric", NumericStringParser()))

    imp_strategy = cfg.get("imputation") or "median"
    steps.append(
        ("imputer", SimpleImputer(strategy=imp_strategy, keep_empty_features=True))
    )

    if cfg.get("outliers") == "iqr_cap":
        steps.append(("iqr_cap", IQRCapper(factor=1.5)))

    skew_tech = cfg.get("skewness")
    if skew_tech == "log1p_transform":
        steps.append(("skew", SafeLog1pTransformer()))
    elif skew_tech == "yeo_johnson":
        steps.append(("skew", PowerTransformer(method="yeo-johnson", standardize=False)))

    scale_tech = cfg.get("scaling")
    if scale_tech == "standard_scaler":
        steps.append(("scaler", StandardScaler()))
    elif scale_tech == "robust_scaler":
        steps.append(("scaler", RobustScaler()))
    elif scale_tech == "minmax_scaler":
        steps.append(("scaler", MinMaxScaler()))

    return Pipeline(steps)


# Builds a scikit-learn Pipeline for a single categorical column covering missing
# imputation and ordinal, one-hot, frequency, or target encoding.
def build_categorical_subpipeline(cfg: dict[str, Any]) -> Pipeline:
    """Assemble an ordered scikit-learn Pipeline for one categorical column."""
    steps: list[tuple[str, Any]] = [("coerce", StringCoercer())]

    if cfg.get("imputation") == "most_frequent":
        steps.append(
            (
                "imputer",
                SimpleImputer(
                    missing_values="__MISSING__",
                    strategy="most_frequent",
                    keep_empty_features=True,
                ),
            )
        )

    enc_tech = cfg.get("encoding")
    if enc_tech == "ordinal_encode":
        cats = cfg.get("ordinal_categories")
        encoder = (
            OrdinalEncoder(
                categories=[cats],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            if cats
            else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        )
        steps.append(("encoder", encoder))
    elif enc_tech == "onehot_encode":
        steps.append(
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        )
    elif enc_tech == "frequency_encode":
        steps.append(("encoder", FrequencyEncoder()))
    elif enc_tech == "target_encode":
        steps.append(("encoder", TargetMeanEncoder(smoothing=10.0)))

    return Pipeline(steps)


# Builds the full ColumnTransformer from feature column metadata and approved
# configs so both live execution and standalone scripts share identical topology.
def build_column_transformer(
    feature_columns: list[str],
    numeric_flags: dict[str, bool],
    col_actions: dict[str, dict[str, Any]],
) -> ColumnTransformer:
    """Construct a ColumnTransformer covering all retained numeric and categorical features."""
    transformers: list[tuple[str, Any, list[str]]] = []
    for col_str in feature_columns:
        cfg = col_actions.get(col_str, {})
        is_numeric = numeric_flags.get(col_str, False) or bool(cfg.get("parse_numeric"))
        if is_numeric:
            transformers.append((f"num_{col_str}", build_numeric_subpipeline(cfg), [col_str]))
        else:
            transformers.append((f"cat_{col_str}", build_categorical_subpipeline(cfg), [col_str]))

        if cfg.get("add_indicator"):
            transformers.append(
                (f"ind_{col_str}", MissingFlagAppendingImputer(), [col_str])
            )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


# Generates a standalone, fully executable Python script that builds and fits the
# exact ColumnTransformer on a training split or loads an exported .pkl for inference.
def generate_standalone_script(
    dataset_filename: str,
    target_column: str | None,
    task_type: str,
    drop_duplicates: bool,
    dropped_columns: list[str],
    feature_columns: list[str],
    numeric_flags: dict[str, bool],
    col_configs: dict[str, dict[str, Any]],
) -> str:
    """Render standalone Python code that executes the complete preprocessing pipeline."""
    lines = [
        '"""Standalone ML Preprocessing Pipeline Script.',
        f"Generated by ML Preprocessing Studio for dataset: {dataset_filename}",
        '"""',
        "",
        "import argparse",
        "import joblib",
        "import numpy as np",
        "import pandas as pd",
        "from sklearn.base import BaseEstimator, TransformerMixin",
        "from sklearn.compose import ColumnTransformer",
        "from sklearn.impute import SimpleImputer",
        "from sklearn.model_selection import train_test_split",
        "from sklearn.pipeline import Pipeline",
        "from sklearn.preprocessing import (",
        "    MinMaxScaler,",
        "    OneHotEncoder,",
        "    OrdinalEncoder,",
        "    PowerTransformer,",
        "    RobustScaler,",
        "    StandardScaler,",
        ")",
        "",
        f"TARGET_COLUMN = {repr(target_column)}",
        f"TASK_TYPE = {repr(task_type)}",
        f"DROP_DUPLICATES = {repr(drop_duplicates)}",
        f"DROPPED_COLUMNS = {repr(sorted(dropped_columns))}",
        f"FEATURE_COLUMNS = {repr(feature_columns)}",
        f"NUMERIC_FLAGS = {repr(numeric_flags)}",
        f"COLUMN_CONFIGS = {repr(col_configs)}",
        "",
        "",
        "class NumericStringParser(BaseEstimator, TransformerMixin):",
        "    def fit(self, X, y=None): return self",
        "    def transform(self, X):",
        "        df = pd.DataFrame(X).copy()",
        "        for col in df.columns:",
        "            cleaned = (df[col].astype(str).str.strip()",
        "                .replace({'nan': np.nan, 'None': np.nan, '': np.nan, '<NA>': np.nan})",
        "                .str.replace(',', '', regex=False)",
        "                .str.replace(r'^[$€£¥₹\\s]+', '', regex=True)",
        "                .str.replace(r'[%\\s]+$', '', regex=True))",
        "            df[col] = pd.to_numeric(cleaned, errors='coerce')",
        "        return df.to_numpy(dtype=np.float64)",
        "    def get_feature_names_out(self, input_features=None): return np.asarray(input_features, dtype=object)",
        "",
        "",
        "class IQRCapper(BaseEstimator, TransformerMixin):",
        "    def __init__(self, factor=1.5): self.factor = factor",
        "    def fit(self, X, y=None):",
        "        arr = np.asarray(X, dtype=np.float64)",
        "        self.lower_bounds_, self.upper_bounds_ = [], []",
        "        for i in range(arr.shape[1]):",
        "            v = arr[:, i][~np.isnan(arr[:, i])]",
        "            if len(v) == 0:",
        "                self.lower_bounds_.append(-np.inf); self.upper_bounds_.append(np.inf)",
        "            else:",
        "                q1, q3 = np.percentile(v, 25), np.percentile(v, 75); iqr = q3 - q1",
        "                self.lower_bounds_.append(q1 - self.factor * iqr if iqr > 0 else -np.inf)",
        "                self.upper_bounds_.append(q3 + self.factor * iqr if iqr > 0 else np.inf)",
        "        return self",
        "    def transform(self, X):",
        "        arr = np.asarray(X, dtype=np.float64).copy()",
        "        for i in range(arr.shape[1]): arr[:, i] = np.clip(arr[:, i], self.lower_bounds_[i], self.upper_bounds_[i])",
        "        return arr",
        "    def get_feature_names_out(self, input_features=None): return np.asarray(input_features, dtype=object)",
        "",
        "",
        "class SafeLog1pTransformer(BaseEstimator, TransformerMixin):",
        "    def fit(self, X, y=None):",
        "        arr = np.asarray(X, dtype=np.float64)",
        "        self.shifts_ = [max(0.0, -float(np.nanmin(arr[:, i]))) if np.any(np.isfinite(arr[:, i])) else 0.0 for i in range(arr.shape[1])]",
        "        return self",
        "    def transform(self, X):",
        "        arr = np.asarray(X, dtype=np.float64).copy()",
        "        for i in range(arr.shape[1]): arr[:, i] = np.log1p(np.maximum(arr[:, i] + self.shifts_[i], 0.0))",
        "        return arr",
        "    def get_feature_names_out(self, input_features=None): return np.asarray(input_features, dtype=object)",
        "",
        "",
        "class FrequencyEncoder(BaseEstimator, TransformerMixin):",
        "    def fit(self, X, y=None):",
        "        df = pd.DataFrame(X).astype(str)",
        "        self.freq_maps_ = [{str(k): float(v) for k, v in df[c].value_counts(normalize=True).items()} for c in df.columns]",
        "        return self",
        "    def transform(self, X):",
        "        df = pd.DataFrame(X).astype(str)",
        "        out = np.zeros((len(df), df.shape[1]), dtype=np.float64)",
        "        for i, c in enumerate(df.columns): out[:, i] = df[c].map(lambda val: self.freq_maps_[i].get(str(val), 0.0)).to_numpy()",
        "        return out",
        "    def get_feature_names_out(self, input_features=None): return np.asarray(input_features, dtype=object)",
        "",
        "",
        "class TargetMeanEncoder(BaseEstimator, TransformerMixin):",
        "    def __init__(self, smoothing=10.0): self.smoothing = smoothing",
        "    def fit(self, X, y=None):",
        "        df = pd.DataFrame(X).astype(str)",
        "        if y is None:",
        "            self.global_mean_ = 0.0; self.target_maps_ = [{} for _ in df.columns]; return self",
        "        ys = pd.Series(y).reset_index(drop=True)",
        "        if pd.api.types.is_numeric_dtype(ys) and not pd.api.types.is_bool_dtype(ys):",
        "            yn = pd.to_numeric(ys, errors='coerce').fillna(0.0)",
        "        else:",
        "            labels = sorted(ys.dropna().astype(str).unique().tolist())",
        "            yn = ys.astype(str).map({l: float(i) for i, l in enumerate(labels)}).fillna(0.0) if len(labels) <= 2 else (ys.astype(str) != str(ys.astype(str).mode().iloc[0])).astype(np.float64)",
        "        self.global_mean_ = float(yn.mean()) if len(yn) else 0.0",
        "        self.target_maps_ = []",
        "        for c in df.columns:",
        "            stats = pd.DataFrame({'cat': df[c].values, 'y': yn.values}).groupby('cat')['y'].agg(['count', 'mean'])",
        "            sm = (stats['count'] * stats['mean'] + self.smoothing * self.global_mean_) / (stats['count'] + self.smoothing)",
        "            self.target_maps_.append({str(k): float(v) for k, v in sm.items()})",
        "        return self",
        "    def transform(self, X):",
        "        df = pd.DataFrame(X).astype(str)",
        "        out = np.zeros((len(df), df.shape[1]), dtype=np.float64)",
        "        for i, c in enumerate(df.columns): out[:, i] = df[c].map(lambda v: self.target_maps_[i].get(str(v), self.global_mean_)).to_numpy()",
        "        return out",
        "    def get_feature_names_out(self, input_features=None): return np.asarray(input_features, dtype=object)",
        "",
        "",
        "class StringCoercer(BaseEstimator, TransformerMixin):",
        "    def fit(self, X, y=None): return self",
        "    def transform(self, X):",
        "        df = pd.DataFrame(X).copy()",
        "        for col in df.columns: df[col] = df[col].where(df[col].notna(), '__MISSING__').astype(str)",
        "        return df.to_numpy(dtype=object)",
        "    def get_feature_names_out(self, input_features=None): return np.asarray(input_features, dtype=object)",
        "",
        "",
        "class MissingFlagAppendingImputer(BaseEstimator, TransformerMixin):",
        "    def fit(self, X, y=None): return self",
        "    def transform(self, X): return pd.DataFrame(X).isna().astype(np.float64).to_numpy()",
        "    def get_feature_names_out(self, input_features=None): return np.asarray([f'{f}__is_missing' for f in input_features], dtype=object)",
        "",
        "",
        "def build_column_transformer():",
        "    transformers = []",
        "    for col in FEATURE_COLUMNS:",
        "        cfg = COLUMN_CONFIGS.get(col, {})",
        "        if NUMERIC_FLAGS.get(col, False) or cfg.get('parse_numeric'):",
        "            steps = []",
        "            if cfg.get('parse_numeric'): steps.append(('parse_numeric', NumericStringParser()))",
        "            steps.append(('imputer', SimpleImputer(strategy=cfg.get('imputation') or 'median', keep_empty_features=True)))",
        "            if cfg.get('outliers') == 'iqr_cap': steps.append(('iqr_cap', IQRCapper(1.5)))",
        "            if cfg.get('skewness') == 'log1p_transform': steps.append(('skew', SafeLog1pTransformer()))",
        "            elif cfg.get('skewness') == 'yeo_johnson': steps.append(('skew', PowerTransformer(method='yeo-johnson', standardize=False)))",
        "            sc = cfg.get('scaling')",
        "            if sc == 'standard_scaler': steps.append(('scaler', StandardScaler()))",
        "            elif sc == 'robust_scaler': steps.append(('scaler', RobustScaler()))",
        "            elif sc == 'minmax_scaler': steps.append(('scaler', MinMaxScaler()))",
        "            transformers.append((f'num_{col}', Pipeline(steps), [col]))",
        "        else:",
        "            steps = [('coerce', StringCoercer())]",
        "            if cfg.get('imputation') == 'most_frequent':",
        "                steps.append(('imputer', SimpleImputer(missing_values='__MISSING__', strategy='most_frequent', keep_empty_features=True)))",
        "            enc = cfg.get('encoding')",
        "            if enc == 'ordinal_encode':",
        "                cats = cfg.get('ordinal_categories')",
        "                steps.append(('encoder', OrdinalEncoder(categories=[cats], handle_unknown='use_encoded_value', unknown_value=-1) if cats else OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)))",
        "            elif enc == 'onehot_encode': steps.append(('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)))",
        "            elif enc == 'frequency_encode': steps.append(('encoder', FrequencyEncoder()))",
        "            elif enc == 'target_encode': steps.append(('encoder', TargetMeanEncoder(10.0)))",
        "            transformers.append((f'cat_{col}', Pipeline(steps), [col]))",
        "        if cfg.get('add_indicator'):",
        "            transformers.append((f'ind_{col}', MissingFlagAppendingImputer(), [col]))",
        "    return ColumnTransformer(transformers=transformers, remainder='drop', verbose_feature_names_out=False)",
        "",
        "",
        "def run_pipeline(input_csv: str, output_csv: str, model_path: str | None = None) -> None:",
        "    df = pd.read_csv(input_csv)",
        "    if DROP_DUPLICATES:",
        "        df = df.drop_duplicates().reset_index(drop=True)",
        "    df = df.drop(columns=[c for c in DROPPED_COLUMNS if c in df.columns])",
        "    y = None",
        "    if TARGET_COLUMN and TARGET_COLUMN in df.columns:",
        "        df = df[df[TARGET_COLUMN].notna()].reset_index(drop=True)",
        "        y = df[TARGET_COLUMN]",
        "        X = df[FEATURE_COLUMNS]",
        "    else:",
        "        X = df[FEATURE_COLUMNS]",
        "    if model_path:",
        "        bundle = joblib.load(model_path)",
        "        ct = bundle['column_transformer']",
        "    else:",
        "        ct = build_column_transformer()",
        "        if len(X) >= 5:",
        "            strat = y if (y is not None and TASK_TYPE == 'classification' and y.value_counts().min() >= 2) else None",
        "            X_train, _, y_train, _ = train_test_split(X, y if y is not None else np.arange(len(X)), test_size=0.2, random_state=42, stratify=strat)",
        "            ct.fit(X_train, y_train if y is not None else None)",
        "        else:",
        "            ct.fit(X, y)",
        "    arr = ct.transform(X)",
        "    cols = [str(c) for c in ct.get_feature_names_out()]",
        "    out_df = pd.DataFrame(arr, columns=cols).replace('__MISSING__', np.nan)",
        "    if y is not None: out_df[TARGET_COLUMN] = y.reset_index(drop=True)",
        "    out_df.to_csv(output_csv, index=False)",
        "    print(f'Saved cleaned dataset {out_df.shape} to {output_csv}')",
        "",
        "",
        "if __name__ == '__main__':",
        "    parser = argparse.ArgumentParser(description='Run ML Preprocessing Studio pipeline')",
        "    parser.add_argument('--input', required=True, help='Path to input CSV')",
        "    parser.add_argument('--output', default='cleaned_output.csv', help='Path to cleaned CSV')",
        "    parser.add_argument('--model', default=None, help='Optional fitted .pkl bundle for inference')",
        "    args = parser.parse_args()",
        "    run_pipeline(args.input, args.output, args.model)",
        "",
    ]
    return "\n".join(lines)


# Computes column-level summary stats on the transformed DataFrame so users can
# inspect before/after missing counts, shape, and numeric means/stds.
def summarize_transformed_df(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize row/column counts, missing cells, numeric stats, and 10-row preview."""
    numeric_cols = [
        c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    numeric_summary: list[dict[str, Any]] = []
    for col in numeric_cols[:12]:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        numeric_summary.append(
            {
                "column": str(col),
                "mean": safe_float(series.mean()) if not series.empty else None,
                "std": safe_float(series.std(ddof=1)) if len(series) > 1 else 0.0,
                "min": safe_float(series.min()) if not series.empty else None,
                "max": safe_float(series.max()) if not series.empty else None,
            }
        )

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_count": int(df.duplicated().sum()),
        "numeric_summary": numeric_summary,
        "preview": build_preview(df, limit=10),
    }


# Executes the approved preprocessing recommendations using a train-split-fitted
# ColumnTransformer to prevent data leakage, and writes all Phase 3 export artifacts.
def execute_preprocessing_pipeline(
    csv_path: str,
    job_id: str,
    output_dir: str,
    recommendations: list[dict[str, Any]],
    profile: dict[str, Any],
) -> dict[str, Any]:
    """Fit preprocessing on train split only, transform data, and save export files."""
    df_raw = read_csv_safely(csv_path)
    target_column = profile.get("target_column")
    task_type = profile.get("task_type", "none")

    drop_duplicates, dropped_columns, col_actions = group_approved_actions(recommendations)
    notes: list[str] = []

    df = df_raw.copy()
    if drop_duplicates:
        before_rows = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        removed = before_rows - len(df)
        if removed > 0:
            notes.append(f"Removed {removed} exact duplicate row(s).")

    if target_column and target_column in dropped_columns:
        dropped_columns.remove(target_column)

    valid_drops = [c for c in dropped_columns if c in df.columns]
    if valid_drops:
        df = df.drop(columns=valid_drops)
        notes.append(f"Dropped {len(valid_drops)} column(s): {', '.join(valid_drops)}.")

    if target_column and target_column in df.columns:
        missing_target = int(df[target_column].isna().sum())
        if missing_target > 0:
            df = df[df[target_column].notna()].reset_index(drop=True)
            notes.append(
                f"Excluded {missing_target} row(s) with missing target '{target_column}'."
            )
        y = df[target_column]
        X = df.drop(columns=[target_column])
    else:
        y = None
        X = df

    if X.shape[1] == 0:
        raise ValueError(
            "All feature columns were marked for dropping. Reject at least one drop recommendation to produce a valid feature matrix."
        )

    col_profile_map = {c["name"]: c for c in profile.get("columns", [])}
    feature_columns = [str(c) for c in X.columns]
    numeric_flags = {
        c: (col_profile_map.get(c, {}).get("logical_type") == "numeric")
        for c in feature_columns
    }
    active_col_configs = {c: col_actions.get(c, {}) for c in feature_columns}

    column_transformer = build_column_transformer(
        feature_columns=feature_columns,
        numeric_flags=numeric_flags,
        col_actions=active_col_configs,
    )

    split_performed = False
    train_rows = len(X)
    test_rows = 0

    if len(X) >= 5:
        stratify_target = None
        if y is not None and task_type == "classification":
            class_counts = y.value_counts()
            if len(class_counts) >= 2 and int(class_counts.min()) >= 2:
                stratify_target = y
        X_train, X_test, y_train, _ = train_test_split(
            X,
            y if y is not None else np.arange(len(X)),
            test_size=0.2,
            random_state=42,
            stratify=stratify_target,
        )
        split_performed = True
        train_rows = len(X_train)
        test_rows = len(X_test)
        column_transformer.fit(X_train, y_train if y is not None else None)
    else:
        notes.append(
            "Dataset has fewer than 5 rows; pipeline fit on all available rows without 80/20 split."
        )
        column_transformer.fit(X, y)

    transformed_array = column_transformer.transform(X)
    try:
        out_feature_names = [str(n) for n in column_transformer.get_feature_names_out()]
    except Exception:
        out_feature_names = [f"feature_{i}" for i in range(transformed_array.shape[1])]

    seen_names: dict[str, int] = {}
    unique_feature_names: list[str] = []
    for name in out_feature_names:
        if name in seen_names:
            seen_names[name] += 1
            unique_feature_names.append(f"{name}_{seen_names[name]}")
        else:
            seen_names[name] = 0
            unique_feature_names.append(name)

    cleaned_df = pd.DataFrame(transformed_array, columns=unique_feature_names).replace(
        "__MISSING__", np.nan
    )
    if y is not None:
        cleaned_df[target_column] = y.reset_index(drop=True)

    out_dir_path = Path(output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    cleaned_csv_path = out_dir_path / f"{job_id}_cleaned_dataset.csv"
    pipeline_pkl_path = out_dir_path / f"{job_id}_preprocessing_pipeline.pkl"
    pipeline_script_path = out_dir_path / f"{job_id}_preprocessing_pipeline.py"

    cleaned_df.to_csv(cleaned_csv_path, index=False)
    joblib.dump(
        {
            "column_transformer": column_transformer,
            "dropped_columns": sorted(valid_drops),
            "drop_duplicates": drop_duplicates,
            "target_column": target_column,
            "feature_columns": feature_columns,
        },
        pipeline_pkl_path,
    )

    script_text = generate_standalone_script(
        dataset_filename=profile.get("filename", "dataset.csv"),
        target_column=target_column,
        task_type=task_type,
        drop_duplicates=drop_duplicates,
        dropped_columns=valid_drops,
        feature_columns=feature_columns,
        numeric_flags=numeric_flags,
        col_configs=active_col_configs,
    )
    pipeline_script_path.write_text(script_text, encoding="utf-8")

    before_summary = {
        "row_count": profile["row_count"],
        "column_count": profile["column_count"],
        "missing_cells": profile["total_missing_cells"],
        "duplicate_count": profile["duplicate_count"],
    }
    after_summary = summarize_transformed_df(cleaned_df)

    return {
        "leakage_prevention": {
            "split_performed": split_performed,
            "train_rows": train_rows,
            "test_rows": test_rows,
            "explanation": (
                f"To prevent data leakage, the dataset was split into {train_rows} training rows (80%) and "
                f"{test_rows} test rows (20%). All imputers, IQR outlier fences, encoders, power transforms, and "
                "scalers were fit strictly on the training split before transforming."
                if split_performed
                else "Dataset was too small (< 5 rows) for an 80/20 split; transformers were fit on all rows."
            ),
        },
        "notes": notes,
        "before": before_summary,
        "after": after_summary,
        "artifacts": {
            "cleaned_csv_path": str(cleaned_csv_path),
            "pipeline_pkl_path": str(pipeline_pkl_path),
            "pipeline_script_path": str(pipeline_script_path),
        },
    }
