"""Dataset profiling service using Pandas and NumPy.

Inspects any uploaded CSV dataset for schema, missingness, skewness,
IQR outliers, numbers stored as text, ID-like/constant/high-cardinality
columns, multicollinearity (>0.9), duplicates, memory footprint, and target
class imbalance without hardcoding any dataset assumptions.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SUPPORTED_ENCODINGS = ("utf-8", "utf-8-sig", "latin-1", "cp1252")
MISSING_WARNING_THRESHOLD_PCT = 30.0
HIGH_CARDINALITY_THRESHOLD = 10
CORRELATION_THRESHOLD = 0.90

ORDINAL_SETS: list[list[str]] = [
    ["low", "medium", "high"],
    ["low", "moderate", "high"],
    ["very low", "low", "medium", "high", "very high"],
    ["small", "medium", "large"],
    ["xs", "s", "m", "l", "xl", "xxl"],
    ["poor", "fair", "good", "very good", "excellent"],
    ["bad", "average", "good", "excellent"],
    ["bronze", "silver", "gold", "platinum"],
    ["basic", "starter", "standard", "pro", "enterprise"],
    ["primary", "secondary", "bachelor", "master", "phd"],
    ["never", "rarely", "sometimes", "often", "always"],
]

NUMERIC_STRING_REGEX = re.compile(r"^[\s$€£¥₹,+-]*\d+(?:\.\d+)?[\s%]*$")


# Reads a CSV file safely across multiple character encodings and raises clear,
# user-friendly errors if the file is empty, malformed, or unreadable.
def read_csv_safely(file_path: str) -> pd.DataFrame:
    """Load a CSV file from disk trying UTF-8 and Latin-1 compatible encodings."""
    last_error: Exception | None = None

    for encoding in SUPPORTED_ENCODINGS:
        try:
            df = pd.read_csv(
                file_path,
                encoding=encoding,
                low_memory=False,
            )
            break
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValueError(
                "The uploaded CSV file is empty or contains no parseable columns."
            ) from exc
        except pd.errors.ParserError as exc:
            raise ValueError(
                f"The CSV file appears corrupted or malformed: {exc}"
            ) from exc
        except Exception as exc:
            raise ValueError(f"Could not read the CSV file: {exc}") from exc
    else:
        raise ValueError(
            "Unable to decode the CSV file using UTF-8 or Latin-1 encodings."
        ) from last_error

    if len(df.columns) == 0 or len(df) == 0:
        raise ValueError(
            "The CSV file contains headers without data rows or has no columns."
        )

    # Normalize duplicate or blank column names so downstream steps never collide.
    seen: dict[str, int] = {}
    cleaned_cols: list[str] = []
    for idx, col in enumerate(df.columns):
        base = str(col).strip() or f"column_{idx}"
        if base in seen:
            seen[base] += 1
            cleaned_cols.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 0
            cleaned_cols.append(base)
    df.columns = cleaned_cols
    return df


# Converts raw byte counts into human-readable units (B, KB, MB) for UI display.
def format_bytes(size_bytes: int) -> str:
    """Format a byte count into a concise human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


# Rounds a scalar numeric value safely, returning None for NaN or Inf so JSON
# serialization and PDF generation never fail on non-finite floats.
def safe_float(value: Any, decimals: int = 4) -> float | None:
    """Convert any numeric scalar into a rounded finite Python float or None."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, decimals)


# Strips currency symbols, commas, and percentage signs from text values so
# numeric data accidentally stored as strings can be detected reliably.
def extract_numeric_from_text_series(series: pd.Series) -> pd.Series:
    """Attempt to coerce formatted numeric strings (e.g., '$1,250.50') to floats."""
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return pd.Series(dtype="float64")
    cleaned = (
        non_null.str.replace(",", "", regex=False)
        .str.replace(r"^[$€£¥₹\s]+", "", regex=True)
        .str.replace(r"[%\s]+$", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


# Detects whether an object/string column actually holds numeric values stored as
# text (for example '$42.50' or '1,200') by checking parse success ratio.
def detect_numbers_stored_as_text(series: pd.Series) -> tuple[bool, int]:
    """Return (is_numeric_text, parseable_count) for non-numeric columns."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False, 0
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if non_null.empty:
        return False, 0

    matches_pattern = non_null.str.match(NUMERIC_STRING_REGEX)
    parsed = extract_numeric_from_text_series(non_null)
    valid_count = int((matches_pattern & parsed.notna()).sum())
    ratio = valid_count / len(non_null)
    return ratio >= 0.80 and valid_count > 0, valid_count


# Checks whether a column represents a unique row identifier (such as user_id
# or UUID) so the recommender can flag it for removal before model training.
def detect_id_like_column(
    col_name: str, series: pd.Series, total_rows: int, logical_type: str
) -> bool:
    """Heuristically identify ID-like columns using name clues and uniqueness."""
    if total_rows < 3:
        return False
    non_null_count = int(series.notna().sum())
    if non_null_count == 0:
        return False
    unique_count = int(series.nunique(dropna=True))
    uniqueness_ratio = unique_count / non_null_count

    lower_name = col_name.lower().strip()
    name_is_id = bool(
        re.search(r"(^id$|_id$|^id_|uuid|guid|record_no|row_num|serial|ssn)", lower_name)
    )

    if name_is_id and uniqueness_ratio >= 0.85:
        return True
    if logical_type == "categorical" and uniqueness_ratio == 1.0 and total_rows >= 10:
        return True
    return False


# Checks if a categorical column's non-null labels match a well-known ordered
# sequence (such as Low/Medium/High) so ordinal encoding can be suggested.
def detect_ordinal_order(series: pd.Series) -> list[str] | None:
    """Return canonical ordered category list if values match a known ordinal scale."""
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return None
    unique_vals = list(dict.fromkeys(non_null.tolist()))
    if len(unique_vals) < 2 or len(unique_vals) > 8:
        return None
    lower_map = {val.lower(): val for val in unique_vals}
    lower_set = set(lower_map.keys())

    for scale in ORDINAL_SETS:
        if lower_set.issubset(set(scale)) and len(lower_set) >= 2:
            ordered = [lower_map[item] for item in scale if item in lower_map]
            return ordered
    return None


# Computes numeric distribution metrics including skewness and IQR outlier count
# while protecting against empty, constant, or single-row numeric columns.
def compute_numeric_metrics(series: pd.Series) -> dict[str, Any]:
    """Compute mean, median, std, min, max, skewness, quartiles, and IQR outliers."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "skewness": None,
            "q1": None,
            "q3": None,
            "iqr": None,
            "iqr_outlier_count": 0,
            "is_non_negative": False,
        }

    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    if iqr > 0:
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        outlier_count = int(((clean < lower_fence) | (clean > upper_fence)).sum())
    else:
        outlier_count = 0

    std_val = float(clean.std(ddof=1)) if len(clean) > 1 else 0.0
    skew_val = float(clean.skew()) if len(clean) > 2 and std_val > 0 else 0.0

    return {
        "mean": safe_float(clean.mean()),
        "median": safe_float(clean.median()),
        "std": safe_float(std_val),
        "min": safe_float(clean.min()),
        "max": safe_float(clean.max()),
        "skewness": safe_float(skew_val),
        "q1": safe_float(q1),
        "q3": safe_float(q3),
        "iqr": safe_float(iqr),
        "iqr_outlier_count": outlier_count,
        "is_non_negative": bool(clean.min() >= 0),
    }


# Computes the top N most frequent non-null categories and their percentage share
# so users can inspect class dominance or inconsistent string formatting.
def compute_top_categories(series: pd.Series, top_n: int = 5) -> list[dict[str, Any]]:
    """Return the top N most frequent values and percentage share for a series."""
    non_null = series.dropna()
    if non_null.empty:
        return []
    total_non_null = len(non_null)
    counts = non_null.astype(str).value_counts().head(top_n)
    return [
        {
            "value": str(val),
            "count": int(cnt),
            "percentage": round((int(cnt) / total_non_null) * 100.0, 2),
        }
        for val, cnt in counts.items()
    ]


# Evaluates per-column quality indicators and constructs explicit warning badges
# for severe missingness, constant values, ID-like columns, and skew/outliers.
def build_column_warnings(
    missing_pct: float,
    unique_count: int,
    total_rows: int,
    is_id_like: bool,
    numbers_as_text: bool,
    is_high_cardinality: bool,
    numeric_metrics: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """Build structured quality warning badges for a single column."""
    warnings: list[dict[str, str]] = []

    if missing_pct >= 100.0:
        warnings.append(
            {
                "code": "all_missing",
                "severity": "danger",
                "label": "100% Missing",
                "detail": "Column contains no non-null values.",
            }
        )
    elif missing_pct > MISSING_WARNING_THRESHOLD_PCT:
        warnings.append(
            {
                "code": "high_missing",
                "severity": "warning",
                "label": f"{missing_pct:.1f}% Missing",
                "detail": f"Exceeds {int(MISSING_WARNING_THRESHOLD_PCT)}% missing threshold.",
            }
        )

    if total_rows > 1 and unique_count == 1 and missing_pct < 100.0:
        warnings.append(
            {
                "code": "constant",
                "severity": "info",
                "label": "Constant",
                "detail": "Zero variance column with only 1 unique value.",
            }
        )

    if is_id_like:
        warnings.append(
            {
                "code": "id_like",
                "severity": "warning",
                "label": "ID-Like",
                "detail": "Unique identifier column that causes memorization if kept.",
            }
        )

    if numbers_as_text:
        warnings.append(
            {
                "code": "numbers_as_text",
                "severity": "warning",
                "label": "Numeric Text",
                "detail": "Numbers appear stored as formatted strings.",
            }
        )

    if is_high_cardinality:
        warnings.append(
            {
                "code": "high_cardinality",
                "severity": "info",
                "label": "High Cardinality",
                "detail": f"More than {HIGH_CARDINALITY_THRESHOLD} unique categories.",
            }
        )

    if numeric_metrics:
        skew = numeric_metrics.get("skewness")
        outliers = numeric_metrics.get("iqr_outlier_count", 0)
        if skew is not None and abs(skew) > 1.0:
            warnings.append(
                {
                    "code": "high_skew",
                    "severity": "info",
                    "label": f"Skewed ({skew:+.2f})",
                    "detail": "Absolute skewness exceeds 1.0.",
                }
            )
        if outliers > 0:
            warnings.append(
                {
                    "code": "outliers",
                    "severity": "info",
                    "label": f"{outliers} Outliers",
                    "detail": "Values outside 1.5x IQR fences.",
                }
            )

    return warnings


# Generates a complete profile dictionary for a single column, handling mixed
# types, numeric-text detection, statistical metrics, and quality warnings.
def profile_column(
    df: pd.DataFrame, col_name: str, target_column: str | None
) -> dict[str, Any]:
    """Profile one DataFrame column for types, missingness, distributions, and flags."""
    series = df[col_name]
    total_rows = len(df)
    missing_count = int(series.isna().sum())
    missing_pct = round((missing_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
    unique_count = int(series.nunique(dropna=True))

    is_bool = pd.api.types.is_bool_dtype(series)
    is_numeric = pd.api.types.is_numeric_dtype(series) and not is_bool
    numbers_as_text, numeric_text_count = detect_numbers_stored_as_text(series)

    # Detect mixed Python object types (e.g., numbers mixed with non-numeric strings).
    is_mixed_type = False
    if series.dtype == "object":
        non_null_types = {type(v).__name__ for v in series.dropna().tolist()[:200]}
        if len(non_null_types) > 1:
            is_mixed_type = True

    logical_type = "numeric" if is_numeric else "categorical"
    is_constant = total_rows > 1 and unique_count <= 1 and missing_pct < 100.0
    is_id_like = (
        False
        if col_name == target_column
        else detect_id_like_column(col_name, series, total_rows, logical_type)
    )
    is_high_cardinality = (
        logical_type == "categorical"
        and not is_id_like
        and not numbers_as_text
        and unique_count > HIGH_CARDINALITY_THRESHOLD
    )
    ordinal_order = (
        detect_ordinal_order(series)
        if logical_type == "categorical" and not numbers_as_text
        else None
    )

    numeric_metrics = compute_numeric_metrics(series) if logical_type == "numeric" else None
    top_categories = (
        compute_top_categories(series, top_n=5)
        if logical_type == "categorical"
        else []
    )

    warnings = build_column_warnings(
        missing_pct=missing_pct,
        unique_count=unique_count,
        total_rows=total_rows,
        is_id_like=is_id_like,
        numbers_as_text=numbers_as_text,
        is_high_cardinality=is_high_cardinality,
        numeric_metrics=numeric_metrics,
    )

    return {
        "name": col_name,
        "dtype": str(series.dtype),
        "logical_type": logical_type,
        "is_target": col_name == target_column,
        "missing_count": missing_count,
        "missing_pct": missing_pct,
        "unique_count": unique_count,
        "is_constant": is_constant,
        "is_id_like": is_id_like,
        "is_high_cardinality": is_high_cardinality,
        "is_mixed_type": is_mixed_type,
        "numbers_stored_as_text": numbers_as_text,
        "numeric_text_count": numeric_text_count,
        "ordinal_order": ordinal_order,
        "numeric_stats": numeric_metrics,
        "top_categories": top_categories,
        "warnings": warnings,
        "has_warning": len(warnings) > 0,
    }


# Computes pairwise Pearson correlations among numeric feature columns and returns
# pairs exceeding |r| > 0.90 so redundant features can be flagged and removed.
def compute_high_correlations(
    df: pd.DataFrame, target_column: str | None, max_cols: int = 100
) -> list[dict[str, Any]]:
    """Find numeric feature pairs whose absolute Pearson correlation exceeds 0.90."""
    numeric_cols = [
        col
        for col in df.columns
        if col != target_column
        and pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_bool_dtype(df[col])
        and df[col].nunique(dropna=True) > 1
    ]
    if len(numeric_cols) < 2:
        return []

    if len(numeric_cols) > max_cols:
        variances = df[numeric_cols].var(numeric_only=True).fillna(0.0)
        numeric_cols = variances.sort_values(ascending=False).head(max_cols).index.tolist()

    corr_matrix = df[numeric_cols].corr(numeric_only=True).abs()
    pairs: list[dict[str, Any]] = []
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            col_a = numeric_cols[i]
            col_b = numeric_cols[j]
            val = corr_matrix.loc[col_a, col_b]
            if pd.notna(val) and float(val) > CORRELATION_THRESHOLD:
                pairs.append(
                    {
                        "column_a": col_a,
                        "column_b": col_b,
                        "correlation": round(float(val), 4),
                    }
                )
    return pairs


# Analyzes target class distribution when a classification target column is selected,
# flagging moderate or severe class imbalance for modeling awareness.
def analyze_target_imbalance(
    df: pd.DataFrame, target_column: str | None, task_type: str
) -> dict[str, Any] | None:
    """Inspect class frequencies and imbalance ratio for a chosen target column."""
    if not target_column or target_column not in df.columns:
        return None
    if task_type != "classification":
        return None

    target_series = df[target_column].dropna()
    if target_series.empty:
        return {
            "target_column": target_column,
            "is_imbalanced": True,
            "severity": "danger",
            "imbalance_ratio": None,
            "classes": [],
            "message": "Target column contains only missing values.",
        }

    counts = target_series.astype(str).value_counts()
    total = int(counts.sum())
    classes = [
        {
            "label": str(label),
            "count": int(cnt),
            "percentage": round((int(cnt) / total) * 100.0, 2),
        }
        for label, cnt in counts.items()
    ]

    if len(classes) < 2:
        return {
            "target_column": target_column,
            "is_imbalanced": True,
            "severity": "warning",
            "imbalance_ratio": None,
            "classes": classes,
            "message": "Target column has only 1 unique class; classification requires >= 2 classes.",
        }

    max_cnt = classes[0]["count"]
    min_cnt = classes[-1]["count"]
    min_pct = classes[-1]["percentage"]
    ratio = round(max_cnt / min_cnt, 2) if min_cnt > 0 else float("inf")
    is_imbalanced = ratio >= 3.0 or min_pct < 25.0

    return {
        "target_column": target_column,
        "is_imbalanced": is_imbalanced,
        "severity": "warning" if is_imbalanced else "ok",
        "imbalance_ratio": ratio,
        "minority_class": classes[-1]["label"],
        "minority_pct": min_pct,
        "classes": classes,
        "message": (
            f"Class imbalance detected (majority:minority ratio {ratio}:1, minority '{classes[-1]['label']}' is {min_pct}%)."
            if is_imbalanced
            else f"Classes are reasonably balanced (ratio {ratio}:1)."
        ),
    }


# Extracts the first N rows of a DataFrame with JSON-safe primitive values so
# both the UI preview table and before/after comparisons render reliably.
def build_preview(df: pd.DataFrame, limit: int = 10) -> dict[str, Any]:
    """Return column names and first N JSON-safe rows from a DataFrame."""
    head_df = df.head(limit)
    rows: list[list[Any]] = []
    for _, row in head_df.iterrows():
        formatted: list[Any] = []
        for col in head_df.columns:
            val = row[col]
            if pd.isna(val):
                formatted.append(None)
            elif isinstance(val, (np.integer,)):
                formatted.append(int(val))
            elif isinstance(val, (np.floating,)):
                formatted.append(safe_float(val, 4))
            elif isinstance(val, (np.bool_, bool)):
                formatted.append(bool(val))
            else:
                formatted.append(str(val))
        rows.append(formatted)
    return {
        "columns": [str(c) for c in head_df.columns],
        "rows": rows,
        "shown_count": len(rows),
    }


# Main Phase 1 profiling orchestrator: loads the CSV, profiles all columns and
# dataset-level diagnostics, and prepares chart payloads for the UI dashboard.
def profile_dataset(
    file_path: str,
    filename: str,
    file_size_bytes: int,
    target_column: str | None = None,
    task_type: str = "none",
) -> dict[str, Any]:
    """Generate a full Phase 1 statistical and quality profile for any CSV file."""
    df = read_csv_safely(file_path)

    valid_target = target_column if target_column in df.columns else None
    normalized_task = task_type if task_type in {"classification", "regression", "none"} else "none"

    row_count = int(len(df))
    column_count = int(len(df.columns))
    duplicate_count = int(df.duplicated().sum())
    memory_bytes = int(df.memory_usage(deep=True).sum())
    total_cells = row_count * column_count
    total_missing_cells = int(df.isna().sum().sum())
    overall_missing_pct = (
        round((total_missing_cells / total_cells) * 100.0, 2) if total_cells > 0 else 0.0
    )

    columns_profile = [
        profile_column(df, str(col), valid_target) for col in df.columns
    ]
    problem_columns = [c for c in columns_profile if c["has_warning"]]
    high_correlations = compute_high_correlations(df, valid_target)
    target_imbalance = analyze_target_imbalance(df, valid_target, normalized_task)

    numeric_count = sum(1 for c in columns_profile if c["logical_type"] == "numeric")
    categorical_count = sum(
        1 for c in columns_profile if c["logical_type"] == "categorical"
    )

    # Build chart-ready payloads for Chart.js on the dashboard.
    missing_chart = sorted(
        [
            {"column": c["name"], "missing_pct": c["missing_pct"]}
            for c in columns_profile
            if c["missing_pct"] > 0
        ],
        key=lambda item: item["missing_pct"],
        reverse=True,
    )[:15]

    return {
        "filename": filename,
        "file_size_bytes": file_size_bytes,
        "file_size_display": format_bytes(file_size_bytes),
        "memory_bytes": memory_bytes,
        "memory_display": format_bytes(memory_bytes),
        "target_column": valid_target,
        "task_type": normalized_task,
        "row_count": row_count,
        "column_count": column_count,
        "numeric_column_count": numeric_count,
        "categorical_column_count": categorical_count,
        "duplicate_count": duplicate_count,
        "total_missing_cells": total_missing_cells,
        "overall_missing_pct": overall_missing_pct,
        "problem_column_count": len(problem_columns),
        "high_correlation_pairs": high_correlations,
        "target_imbalance": target_imbalance,
        "columns": columns_profile,
        "all_column_names": [str(c) for c in df.columns],
        "preview": build_preview(df, limit=10),
        "chart_data": {
            "missing_by_column": missing_chart,
            "type_counts": {
                "numeric": numeric_count,
                "categorical": categorical_count,
            },
        },
    }
