"""Shared pytest fixtures for ML Preprocessing Studio test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from app import create_app
from config import TestConfig


# Provides an isolated Flask test client backed by an in-memory SQLite database.
@pytest.fixture
def client(tmp_path: Path):
    """Create a Flask test client with temporary upload and output directories."""
    class TempTestConfig(TestConfig):
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        OUTPUT_FOLDER = str(tmp_path / "outputs")
        INSTANCE_FOLDER = str(tmp_path / "instance")

    app = create_app(TempTestConfig)
    with app.test_client() as test_client:
        yield test_client


# Writes a realistic messy CSV fixture containing duplicates, missingness,
# numeric-text, ID-like columns, constant columns, skewness, and outliers.
@pytest.fixture
def messy_csv_path(tmp_path: Path) -> Path:
    """Create a temporary messy CSV file covering common data quality issues."""
    csv_content = (
        "user_id,age,income_str,score,score_dup,tier,city,sparse_note,const_col,target\n"
        "ID-1,25,$40000,10,10,Low,NYC,,same,0\n"
        "ID-2,30,$50000,20,20,Medium,LA,,same,0\n"
        "ID-3,,$60000,30,30,High,SF,,same,0\n"
        "ID-4,40,$70000,40,40,Low,Austin,,same,0\n"
        "ID-5,35,$80000,50,50,Medium,Boston,,same,1\n"
        "ID-6,45,$90000,60,60,High,Seattle,,same,0\n"
        "ID-7,50,$100000,70,70,Low,Chicago,,same,0\n"
        "ID-8,29,$55000,25,25,Medium,Miami,,same,1\n"
        "ID-9,33,$65000,35,35,High,Denver,,same,0\n"
        "ID-10,60,$950000,900,900,High,NYC,rare note,same,0\n"
        "ID-1,25,$40000,10,10,Low,NYC,,same,0\n"
    )
    path = tmp_path / "messy.csv"
    path.write_text(csv_content, encoding="utf-8")
    return path
