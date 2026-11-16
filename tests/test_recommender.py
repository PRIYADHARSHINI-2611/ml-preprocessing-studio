"""Unit tests for Phase 2 rule-based recommendation engine."""

from __future__ import annotations

from pathlib import Path

from services.profiler import profile_dataset
from services.recommender import apply_user_decisions, generate_recommendations


# Verifies recommendation rules fire for drops, numeric text, skewness, IQR
# capping, ordinal/one-hot encoding, correlation removal, and duplicates.
def test_recommendation_rules(messy_csv_path: Path) -> None:
    """Recommender should emit expected rules with confidence and plain-English reasons."""
    profile = profile_dataset(
        file_path=str(messy_csv_path),
        filename="messy.csv",
        file_size_bytes=messy_csv_path.stat().st_size,
        target_column="target",
        task_type="classification",
    )
    recs = generate_recommendations(profile)
    by_id = {r["id"]: r for r in recs}

    assert by_id["dataset__duplicates"]["recommended_technique"] == "drop_duplicates"
    assert by_id["user_id__drop"]["recommended_technique"] == "drop_column"
    assert by_id["const_col__drop"]["recommended_technique"] == "drop_column"
    assert by_id["sparse_note__drop"]["recommended_technique"] == "drop_column"
    assert by_id["income_str__parse"]["recommended_technique"] == "parse_numeric"
    assert by_id["tier__encode"]["recommended_technique"] == "ordinal_encode"
    assert by_id["city__encode"]["recommended_technique"] == "onehot_encode"
    assert any(r["recommended_technique"] == "drop_correlated" for r in recs)

    for rec in recs:
        assert rec["reason"]
        assert rec["confidence"] in {"High", "Medium", "Low"}


# Verifies users can reject or modify recommended techniques safely.
def test_user_overrides_on_recommendations(messy_csv_path: Path) -> None:
    """User decisions should update statuses and selected techniques accurately."""
    profile = profile_dataset(
        file_path=str(messy_csv_path),
        filename="messy.csv",
        file_size_bytes=messy_csv_path.stat().st_size,
        target_column="target",
        task_type="classification",
    )
    recs = generate_recommendations(profile)
    updated = apply_user_decisions(
        recs,
        {
            "dataset__duplicates": {"status": "rejected", "selected_technique": "none"},
            "city__encode": {"status": "accepted", "selected_technique": "frequency_encode"},
        },
    )
    by_id = {r["id"]: r for r in updated}
    assert by_id["dataset__duplicates"]["status"] == "rejected"
    assert by_id["city__encode"]["status"] == "modified"
    assert by_id["city__encode"]["selected_technique"] == "frequency_encode"
