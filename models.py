"""SQLAlchemy database models for dataset upload and preprocessing history."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


# Represents a single uploaded dataset job, storing its profile, user-reviewed
# recommendations, applied preprocessing steps, and generated export file paths.
class DatasetJob(db.Model):
    __tablename__ = "dataset_jobs"

    id = db.Column(db.String(32), primary_key=True)
    original_filename = db.Column(db.String(255), nullable=False)
    stored_csv_path = db.Column(db.String(512), nullable=False)
    file_size_bytes = db.Column(db.Integer, nullable=False)
    target_column = db.Column(db.String(255), nullable=True)
    task_type = db.Column(db.String(32), nullable=False, default="none")

    row_count = db.Column(db.Integer, nullable=False, default=0)
    column_count = db.Column(db.Integer, nullable=False, default=0)
    duplicate_count = db.Column(db.Integer, nullable=False, default=0)
    problem_column_count = db.Column(db.Integer, nullable=False, default=0)

    profile_json = db.Column(db.Text, nullable=False)
    recommendations_json = db.Column(db.Text, nullable=False, default="[]")
    applied_steps_json = db.Column(db.Text, nullable=True)
    preprocessing_result_json = db.Column(db.Text, nullable=True)
    ai_summary = db.Column(db.Text, nullable=True)

    cleaned_csv_path = db.Column(db.String(512), nullable=True)
    report_pdf_path = db.Column(db.String(512), nullable=True)
    pipeline_script_path = db.Column(db.String(512), nullable=True)
    pipeline_pkl_path = db.Column(db.String(512), nullable=True)

    status = db.Column(db.String(32), nullable=False, default="profiled")
    created_at = db.Column(
        db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc)
    )

    # Deserializes the stored JSON dataset profile into a Python dictionary.
    def get_profile(self) -> dict[str, Any]:
        return json.loads(self.profile_json) if self.profile_json else {}

    # Deserializes the stored recommendation list into Python dictionaries.
    def get_recommendations(self) -> list[dict[str, Any]]:
        return json.loads(self.recommendations_json) if self.recommendations_json else []

    # Deserializes the applied preprocessing steps list into Python dictionaries.
    def get_applied_steps(self) -> list[dict[str, Any]]:
        return json.loads(self.applied_steps_json) if self.applied_steps_json else []

    # Deserializes the before/after preprocessing result summary dictionary.
    def get_preprocessing_result(self) -> dict[str, Any] | None:
        return (
            json.loads(self.preprocessing_result_json)
            if self.preprocessing_result_json
            else None
        )
