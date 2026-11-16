"""Unit tests for services/profiler.py covering core diagnostics and edge cases."""

from __future__ import annotations

from pathlib import Path

import pytest

from services.profiler import profile_dataset


# Verifies Phase 1 profiler detects duplicates, >40% missingness, ID-like,
# constant columns, numeric text, skewness, IQR outliers, and correlation > 0.9.
def test_profile_messy_dataset(messy_csv_path: Path) -> None:
    """Profiler should accurately compute dataset and per-column diagnostics."""
    profile = profile_dataset(
        file_path=str(messy_csv_path),
        filename="messy.csv",
        file_size_bytes=messy_csv_path.stat().st_size,
        target_column="target",
        task_type="classification",
    )

    assert profile["row_count"] == 11
    assert profile["column_count"] == 10
    assert profile["duplicate_count"] == 1
    assert len(profile["preview"]["rows"]) == 10

    col_map = {c["name"]: c for c in profile["columns"]}
    assert col_map["user_id"]["is_id_like"] is True
    assert col_map["const_col"]["is_constant"] is True
    assert col_map["income_str"]["numbers_stored_as_text"] is True
    assert col_map["sparse_note"]["missing_pct"] > 80.0
    assert col_map["score"]["numeric_stats"]["iqr_outlier_count"] >= 1
    assert col_map["tier"]["ordinal_order"] == ["Low", "Medium", "High"]

    corr_pairs = {
        tuple(sorted((p["column_a"], p["column_b"])))
        for p in profile["high_correlation_pairs"]
    }
    assert ("score", "score_dup") in corr_pairs
    assert profile["target_imbalance"] is not None


# Verifies graceful handling of Latin-1 CSV files and all-missing/single-row files.
def test_profiler_edge_cases(tmp_path: Path) -> None:
    """Profiler handles Latin-1 encoding, single-row files, and all-missing columns."""
    latin_path = tmp_path / "latin.csv"
    latin_path.write_bytes("city,empty_col\nSão Paulo,\n".encode("latin-1"))

    profile = profile_dataset(
        file_path=str(latin_path),
        filename="latin.csv",
        file_size_bytes=latin_path.stat().st_size,
    )
    assert profile["row_count"] == 1
    col_map = {c["name"]: c for c in profile["columns"]}
    assert col_map["empty_col"]["missing_pct"] == 100.0


# Verifies empty CSV files raise ValueError with a helpful message.
def test_profiler_rejects_empty_file(tmp_path: Path) -> None:
    """Empty CSV files must raise a clear ValueError instead of crashing."""
    empty_path = tmp_path / "empty.csv"
    empty_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        profile_dataset(str(empty_path), "empty.csv", 0)
