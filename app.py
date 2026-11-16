"""Flask web application for ML Preprocessing Studio (Phases 1–5)."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from flask_wtf.csrf import CSRFProtect
from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from config import Config
from models import DatasetJob, db
from services.gemini_service import (
    answer_dataset_question,
    explain_technique_with_rag,
    generate_dataset_summary,
)
from services.preprocessor import execute_preprocessing_pipeline
from services.profiler import profile_dataset
from services.rag_service import RAGRetriever
from services.recommender import apply_user_decisions, generate_recommendations
from services.report_generator import generate_pdf_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)
csrf = CSRFProtect()


# Checks whether an uploaded filename ends with .csv to reject unsupported formats.
def is_allowed_file(filename: str, allowed_extensions: set[str]) -> bool:
    """Return True if filename has an allowed extension."""
    if not filename or "." not in filename:
        return False
    return Path(filename).suffix.lower() in allowed_extensions


# Validates an uploaded FileStorage object for existence, .csv extension,
# non-empty byte size, and maximum upload size limit.
def validate_uploaded_file(
    file_storage: FileStorage | None, max_bytes: int, allowed_extensions: set[str]
) -> tuple[bool, str, int]:
    """Validate uploaded CSV presence, extension, non-empty size, and size limit."""
    if file_storage is None or not file_storage.filename:
        return False, "Please select a CSV file before uploading.", 0

    if not is_allowed_file(file_storage.filename, allowed_extensions):
        return False, "Invalid file type. Only .csv files are supported.", 0

    stream = file_storage.stream
    stream.seek(0, os.SEEK_END)
    file_size = stream.tell()
    stream.seek(0)

    if file_size == 0:
        return False, "The uploaded file is empty (0 bytes).", 0

    if file_size > max_bytes:
        return (
            False,
            f"File exceeds the {max_bytes // (1024 * 1024)} MB size limit.",
            file_size,
        )

    sample = stream.read(8192)
    stream.seek(0)
    if b"\x00" in sample:
        return False, "The uploaded file appears to be binary rather than a valid text CSV.", file_size

    return True, "", file_size


# Deletes stale uploaded CSVs and generated outputs older than retention_hours
# that are no longer referenced by active history records, preventing disk bloat.
def cleanup_old_files(
    directories: list[Path], retention_hours: int, active_paths: set[str]
) -> int:
    """Remove expired temporary files not referenced by stored SQLite jobs."""
    if retention_hours <= 0:
        return 0
    cutoff = time.time() - (retention_hours * 3600)
    removed = 0
    for directory in directories:
        if not directory.is_dir():
            continue
        for entry in directory.iterdir():
            if entry.name == ".gitkeep" or not entry.is_file():
                continue
            resolved = str(entry.resolve())
            if resolved in active_paths:
                continue
            try:
                if entry.stat().st_mtime < cutoff:
                    entry.unlink(missing_ok=True)
                    removed += 1
            except OSError as exc:
                logger.warning("Failed to remove expired file %s: %s", entry, exc)
    return removed


# Collects all file paths currently tracked in SQLite without loading large JSON columns.
def get_active_job_paths() -> set[str]:
    """Return resolved file paths referenced by existing DatasetJob rows."""
    paths: set[str] = set()
    rows = db.session.query(
        DatasetJob.stored_csv_path,
        DatasetJob.cleaned_csv_path,
        DatasetJob.report_pdf_path,
        DatasetJob.pipeline_script_path,
        DatasetJob.pipeline_pkl_path,
    ).all()
    for row in rows:
        for raw in row:
            if raw:
                paths.add(str(Path(raw).resolve()))
    return paths


# Removes all disk artifacts associated with a DatasetJob when deleted from history.
def delete_job_files(job: DatasetJob) -> None:
    """Safely unlink stored CSV and output files belonging to a job."""
    for raw in (
        job.stored_csv_path,
        job.cleaned_csv_path,
        job.report_pdf_path,
        job.pipeline_script_path,
        job.pipeline_pkl_path,
    ):
        if raw:
            try:
                Path(raw).unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Could not delete file %s: %s", raw, exc)


# Creates and configures the Flask application, SQLite database, CSRF protection,
# RAG retriever, and all route handlers.
def create_app(config_class: type[Config] = Config) -> Flask:
    """Application factory creating a configured Flask instance."""
    app = Flask(__name__)
    app.config.from_object(config_class)

    for folder_key in ("UPLOAD_FOLDER", "OUTPUT_FOLDER", "INSTANCE_FOLDER"):
        Path(app.config[folder_key]).mkdir(parents=True, exist_ok=True)

    db.init_app(app)
    csrf.init_app(app)

    with app.app_context():
        db.create_all()

    retriever = RAGRetriever(
        kb_dir=app.config["KNOWLEDGE_BASE_FOLDER"],
        api_key=app.config.get("GEMINI_API_KEY", ""),
        embedding_model=app.config.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"),
    )
    app.extensions["rag_retriever"] = retriever

    # Attaches defensive security headers to every HTTP response.
    @app.after_request
    def apply_security_headers(response):
        """Set standard security headers to mitigate MIME sniffing and clickjacking."""
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    # Handles oversized HTTP uploads (> MAX_CONTENT_LENGTH) cleanly.
    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge):
        """Return a clear 413 error message when upload exceeds max size."""
        max_mb = app.config["MAX_UPLOAD_MB"]
        return (
            render_template(
                "index.html",
                error_message=f"File exceeds the {max_mb} MB maximum upload limit.",
            ),
            413,
        )

    # Renders the landing upload view.
    @app.route("/", methods=["GET"])
    def index():
        """Render the CSV upload page."""
        return render_template("index.html", error_message=None)

    # Validates and saves an uploaded CSV, profiles it, generates Phase 2
    # recommendations and Phase 4 summary, persists the job in SQLite, and redirects.
    @app.route("/upload", methods=["POST"])
    def upload_csv():
        """Accept CSV upload, validate, profile, recommend, and save to SQLite."""
        uploaded_file = request.files.get("file")
        is_valid, error_message, file_size = validate_uploaded_file(
            uploaded_file,
            max_bytes=app.config["MAX_CONTENT_LENGTH"],
            allowed_extensions=app.config["ALLOWED_EXTENSIONS"],
        )
        if not is_valid or uploaded_file is None:
            return render_template("index.html", error_message=error_message), 400

        target_column = (request.form.get("target_column") or "").strip() or None
        task_type = (request.form.get("task_type") or "none").strip().lower()
        if task_type not in {"classification", "regression", "none"}:
            task_type = "none"

        safe_name = secure_filename(uploaded_file.filename or "dataset.csv")
        if not safe_name.lower().endswith(".csv"):
            safe_name = f"{safe_name}.csv"

        job_id = uuid.uuid4().hex[:12]
        saved_csv_path = Path(app.config["UPLOAD_FOLDER"]) / f"{job_id}_{safe_name}"

        try:
            cleanup_old_files(
                directories=[
                    Path(app.config["UPLOAD_FOLDER"]),
                    Path(app.config["OUTPUT_FOLDER"]),
                ],
                retention_hours=app.config["UPLOAD_RETENTION_HOURS"],
                active_paths=get_active_job_paths(),
            )
            uploaded_file.save(str(saved_csv_path))

            profile = profile_dataset(
                file_path=str(saved_csv_path),
                filename=uploaded_file.filename or safe_name,
                file_size_bytes=file_size,
                target_column=target_column,
                task_type=task_type,
            )
            recommendations = generate_recommendations(profile)
            summary_payload = generate_dataset_summary(
                retriever=app.extensions["rag_retriever"],
                profile=profile,
                recommendations=recommendations,
                api_key=app.config.get("GEMINI_API_KEY", ""),
                model=app.config.get("GEMINI_MODEL", "gemini-4-hydrogen"),
            )

            job = DatasetJob(
                id=job_id,
                original_filename=uploaded_file.filename or safe_name,
                stored_csv_path=str(saved_csv_path),
                file_size_bytes=file_size,
                target_column=profile.get("target_column"),
                task_type=profile.get("task_type", "none"),
                row_count=profile["row_count"],
                column_count=profile["column_count"],
                duplicate_count=profile["duplicate_count"],
                problem_column_count=profile["problem_column_count"],
                profile_json=json.dumps(profile),
                recommendations_json=json.dumps(recommendations),
                ai_summary=summary_payload["summary"],
                status="profiled",
            )
            db.session.add(job)
            db.session.commit()
            return redirect(url_for("view_job", job_id=job_id))
        except ValueError as exc:
            saved_csv_path.unlink(missing_ok=True)
            logger.warning("CSV validation/parse failure: %s", exc)
            return render_template("index.html", error_message=str(exc)), 400
        except Exception as exc:
            saved_csv_path.unlink(missing_ok=True)
            logger.exception("Unexpected error during CSV upload/profiling: %s", exc)
            return (
                render_template(
                    "index.html",
                    error_message="An unexpected error occurred while processing the CSV file.",
                ),
                500,
            )

    # Renders the full Dataset Profile, Recommendations, Exports, and RAG Chat workspace.
    @app.route("/job/<job_id>", methods=["GET"])
    def view_job(job_id: str):
        """Render the 4-phase workspace for an existing DatasetJob."""
        job = db.session.get(DatasetJob, job_id)
        if job is None:
            abort(404)

        return render_template(
            "profile.html",
            job=job,
            profile=job.get_profile(),
            recommendations=job.get_recommendations(),
            preprocessing_result=job.get_preprocessing_result(),
        )

    # Updates target column and task type for an uploaded dataset and recalculates
    # profile metrics (e.g., class imbalance) and recommendations.
    @app.route("/job/<job_id>/retarget", methods=["POST"])
    def retarget_job(job_id: str):
        """Re-profile and re-recommend after changing target column or task type."""
        job = db.session.get(DatasetJob, job_id)
        if job is None:
            abort(404)

        target_column = (request.form.get("target_column") or "").strip() or None
        task_type = (request.form.get("task_type") or "none").strip().lower()
        if task_type not in {"classification", "regression", "none"}:
            task_type = "none"

        try:
            profile = profile_dataset(
                file_path=job.stored_csv_path,
                filename=job.original_filename,
                file_size_bytes=job.file_size_bytes,
                target_column=target_column,
                task_type=task_type,
            )
            recommendations = generate_recommendations(profile)
            summary_payload = generate_dataset_summary(
                retriever=app.extensions["rag_retriever"],
                profile=profile,
                recommendations=recommendations,
                api_key=app.config.get("GEMINI_API_KEY", ""),
                model=app.config.get("GEMINI_MODEL", "gemini-4-hydrogen"),
            )

            job.target_column = profile.get("target_column")
            job.task_type = profile.get("task_type", "none")
            job.problem_column_count = profile["problem_column_count"]
            job.profile_json = json.dumps(profile)
            job.recommendations_json = json.dumps(recommendations)
            job.ai_summary = summary_payload["summary"]
            job.preprocessing_result_json = None
            job.applied_steps_json = None
            job.status = "profiled"
            db.session.commit()
            flash("Target configuration updated and recommendations refreshed.", "success")
        except Exception as exc:
            logger.exception("Failed to retarget job %s: %s", job_id, exc)
            flash(f"Could not update target configuration: {exc}", "danger")

        return redirect(url_for("view_job", job_id=job_id))

    # Applies the user's accepted/modified preprocessing steps on an 80/20 split,
    # saves cleaned CSV, joblib pipeline, standalone script, and PDF report.
    @app.route("/job/<job_id>/apply", methods=["POST"])
    def apply_preprocessing(job_id: str):
        """Execute approved preprocessing steps and generate export artifacts."""
        job = db.session.get(DatasetJob, job_id)
        if job is None:
            return jsonify({"ok": False, "error": "Dataset job not found."}), 404

        payload = request.get_json(silent=True) or {}
        decisions = payload.get("decisions", {})

        try:
            profile = job.get_profile()
            updated_recs = apply_user_decisions(job.get_recommendations(), decisions)

            result = execute_preprocessing_pipeline(
                csv_path=job.stored_csv_path,
                job_id=job.id,
                output_dir=app.config["OUTPUT_FOLDER"],
                recommendations=updated_recs,
                profile=profile,
            )

            pdf_path = Path(app.config["OUTPUT_FOLDER"]) / f"{job.id}_preprocessing_report.pdf"
            generate_pdf_report(
                output_path=str(pdf_path),
                profile=profile,
                recommendations=updated_recs,
                preprocessing_result=result,
                ai_summary=job.ai_summary,
            )

            artifacts = result["artifacts"]
            job.recommendations_json = json.dumps(updated_recs)
            job.applied_steps_json = json.dumps(
                [r for r in updated_recs if r.get("status") != "rejected"]
            )
            job.preprocessing_result_json = json.dumps(result)
            job.cleaned_csv_path = artifacts["cleaned_csv_path"]
            job.pipeline_pkl_path = artifacts["pipeline_pkl_path"]
            job.pipeline_script_path = artifacts["pipeline_script_path"]
            job.report_pdf_path = str(pdf_path)
            job.status = "preprocessed"
            db.session.commit()

            return jsonify({"ok": True, "result": result})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            logger.exception("Pipeline execution error on job %s: %s", job_id, exc)
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "Failed to execute preprocessing pipeline.",
                    }
                ),
                500,
            )

    # Explains 'Why this technique?' for a given recommendation ID using RAG + Gemini.
    @app.route("/job/<job_id>/explain", methods=["POST"])
    def explain_recommendation(job_id: str):
        """Return a RAG-grounded explanation for a specific recommendation."""
        job = db.session.get(DatasetJob, job_id)
        if job is None:
            return jsonify({"ok": False, "error": "Dataset job not found."}), 404

        payload = request.get_json(silent=True) or {}
        rec_id = payload.get("rec_id")
        recs = job.get_recommendations()
        match = next((r for r in recs if r["id"] == rec_id), None)
        if match is None:
            return jsonify({"ok": False, "error": "Recommendation not found."}), 404

        explanation = explain_technique_with_rag(
            retriever=app.extensions["rag_retriever"],
            recommendation=match,
            profile=job.get_profile(),
            api_key=app.config.get("GEMINI_API_KEY", ""),
            model=app.config.get("GEMINI_MODEL", "gemini-4-hydrogen"),
        )
        return jsonify({"ok": True, **explanation})

    # Answers user questions in the 'Ask about your dataset' chat box.
    @app.route("/job/<job_id>/chat", methods=["POST"])
    def chat_about_dataset(job_id: str):
        """Answer a user question using dataset profile + RAG + Gemini fallback."""
        job = db.session.get(DatasetJob, job_id)
        if job is None:
            return jsonify({"ok": False, "error": "Dataset job not found."}), 404

        payload = request.get_json(silent=True) or {}
        question = (payload.get("question") or "").strip()
        if not question:
            return jsonify({"ok": False, "error": "Please enter a question."}), 400

        reply = answer_dataset_question(
            question=question,
            retriever=app.extensions["rag_retriever"],
            profile=job.get_profile(),
            recommendations=job.get_recommendations(),
            api_key=app.config.get("GEMINI_API_KEY", ""),
            model=app.config.get("GEMINI_MODEL", "gemini-4-hydrogen"),
        )
        return jsonify({"ok": True, **reply})

    # Serves generated CSV, PDF report, standalone Python script, or joblib pickle.
    @app.route("/job/<job_id>/download/<artifact>", methods=["GET"])
    def download_artifact(job_id: str, artifact: str):
        """Send generated export artifact as a file download."""
        job = db.session.get(DatasetJob, job_id)
        if job is None:
            abort(404)

        mapping: dict[str, tuple[str | None, str]] = {
            "csv": (job.cleaned_csv_path, "cleaned_dataset.csv"),
            "pdf": (job.report_pdf_path, "preprocessing_report.pdf"),
            "script": (job.pipeline_script_path, "preprocessing_pipeline.py"),
            "pkl": (job.pipeline_pkl_path, "preprocessing_pipeline.pkl"),
        }
        if artifact not in mapping:
            abort(404)

        file_path, download_name = mapping[artifact]
        if not file_path or not Path(file_path).is_file():
            abort(404)

        return send_file(
            file_path,
            as_attachment=True,
            download_name=download_name,
        )

    # Renders the SQLite history table of all uploaded and preprocessed datasets.
    @app.route("/history", methods=["GET"])
    def history():
        """Display past dataset uploads, statuses, and download actions."""
        jobs = DatasetJob.query.order_by(DatasetJob.created_at.desc()).all()
        return render_template("history.html", jobs=jobs)

    # Deletes a job record from SQLite and cleans up its stored files from disk.
    @app.route("/history/<job_id>/delete", methods=["POST"])
    def delete_job(job_id: str):
        """Delete a dataset job from SQLite and remove its files from disk."""
        job = db.session.get(DatasetJob, job_id)
        if job is None:
            abort(404)
        delete_job_files(job)
        db.session.delete(job)
        db.session.commit()
        flash(f"Deleted '{job.original_filename}' from history.", "info")
        return redirect(url_for("history"))

    # Renders a friendly 404 page redirecting users back to upload or history.
    @app.errorhandler(404)
    def handle_not_found(_err):
        """Handle missing pages or dataset IDs gracefully."""
        return (
            render_template(
                "index.html",
                error_message="The requested dataset or page was not found.",
            ),
            404,
        )

    return app


app = create_app()

if __name__ == "__main__":
    is_dev = os.environ.get("FLASK_ENV", "development").lower() == "development"
    app.run(debug=is_dev, host="127.0.0.1", port=5000)
