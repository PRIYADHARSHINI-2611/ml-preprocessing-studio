"""Unit tests for Phase 2/3 scikit-learn pipeline execution and artifact generation."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from services.preprocessor import execute_preprocessing_pipeline
from services.profiler import profile_dataset
from services.recommender import generate_recommendations


# Verifies leakage-safe 80/20 splitting, zero missing values after cleaning,
# and valid CSV, joblib pickle, and standalone Python script artifacts.
def test_pipeline_execution_and_artifacts(messy_csv_path: Path, tmp_path: Path) -> None:
    """Pipeline execution should eliminate missingness/duplicates and write all exports."""
    profile = profile_dataset(
        file_path=str(messy_csv_path),
        filename="messy.csv",
        file_size_bytes=messy_csv_path.stat().st_size,
        target_column="target",
        task_type="classification",
    )
    recs = generate_recommendations(profile)
    out_dir = tmp_path / "outputs"

    result = execute_preprocessing_pipeline(
        csv_path=str(messy_csv_path),
        job_id="testjob1",
        output_dir=str(out_dir),
        recommendations=recs,
        profile=profile,
    )

    assert result["leakage_prevention"]["split_performed"] is True
    assert result["after"]["missing_cells"] == 0
    assert result["after"]["duplicate_count"] == 0
    assert result["after"]["row_count"] == 10

    cleaned_csv = Path(result["artifacts"]["cleaned_csv_path"])
    pkl_path = Path(result["artifacts"]["pipeline_pkl_path"])
    script_path = Path(result["artifacts"]["pipeline_script_path"])

    assert cleaned_csv.is_file()
    assert pkl_path.is_file()
    assert script_path.is_file()

    cleaned_df = pd.read_csv(cleaned_csv)
    assert len(cleaned_df) == 10
    bundle = joblib.load(pkl_path)
    assert "column_transformer" in bundle
    assert "class NumericStringParser" in script_path.read_text(encoding="utf-8")


# Verifies single-row CSV and non-numeric target edge cases execute cleanly.
def test_pipeline_single_row_and_string_target(tmp_path: Path) -> None:
    """Pipeline should skip 80/20 split gracefully on <5 rows and preserve text targets."""
    csv_path = tmp_path / "tiny.csv"
    csv_path.write_text("feat,label\n12.5,Yes\n", encoding="utf-8")

    profile = profile_dataset(
        str(csv_path), "tiny.csv", csv_path.stat().st_size,
        target_column="label", task_type="classification",
    )
    recs = generate_recommendations(profile)
    result = execute_preprocessing_pipeline(
        str(csv_path), "tinyjob", str(tmp_path / "out"), recs, profile
    )

    assert result["leakage_prevention"]["split_performed"] is False
    assert result["after"]["row_count"] == 1
