"""Unit and integration tests for ReportLab PDF generation, RAG retrieval, and Flask routes."""

from __future__ import annotations

import io
from pathlib import Path

from services.gemini_service import answer_dataset_question, explain_technique_with_rag
from services.profiler import profile_dataset
from services.rag_service import RAGRetriever
from services.recommender import generate_recommendations
from services.report_generator import generate_pdf_report


# Verifies ReportLab generates a valid non-empty PDF document with PDF magic header.
def test_pdf_report_generation(messy_csv_path: Path, tmp_path: Path) -> None:
    """Generated ReportLab PDF file should exist and begin with %PDF header."""
    profile = profile_dataset(
        str(messy_csv_path), "messy.csv", messy_csv_path.stat().st_size
    )
    recs = generate_recommendations(profile)
    pdf_path = tmp_path / "report.pdf"

    generate_pdf_report(
        output_path=str(pdf_path),
        profile=profile,
        recommendations=recs,
        preprocessing_result=None,
        ai_summary="Sample test summary.",
    )

    assert pdf_path.is_file()
    raw_bytes = pdf_path.read_bytes()
    assert raw_bytes.startswith(b"%PDF")
    assert len(raw_bytes) > 1000


# Verifies TF-IDF RAG retrieval and rule-based Gemini fallback work offline.
def test_rag_retrieval_and_gemini_fallback(messy_csv_path: Path) -> None:
    """RAG retriever and Gemini fallback should return grounded explanations offline."""
    kb_dir = Path(__file__).resolve().parent.parent / "knowledge_base"
    retriever = RAGRetriever(kb_dir=str(kb_dir), api_key="")
    chunks = retriever.retrieve("IQR outlier capping and skewed log transform", top_k=2)
    assert len(chunks) == 2

    profile = profile_dataset(
        str(messy_csv_path), "messy.csv", messy_csv_path.stat().st_size
    )
    recs = generate_recommendations(profile)

    explanation = explain_technique_with_rag(retriever, recs[0], profile, api_key="")
    assert explanation["source"] == "rule-based+rag"
    assert len(explanation["explanation"]) > 20

    chat_reply = answer_dataset_question(
        "What should I do about user_id?", retriever, profile, recs, api_key=""
    )
    assert chat_reply["source"] == "rule-based+rag"
    assert "user_id" in chat_reply["answer"]


# Verifies Flask upload validation, profiling redirect, and history routes end-to-end.
def test_flask_upload_and_history_routes(client) -> None:
    """Flask routes should validate invalid files and persist valid uploads to SQLite."""
    bad_resp = client.post(
        "/upload",
        data={"file": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert bad_resp.status_code == 400

    csv_bytes = b"a,b,target\n1,x,0\n2,y,1\n3,x,0\n4,y,1\n5,x,0\n"
    ok_resp = client.post(
        "/upload",
        data={
            "file": (io.BytesIO(csv_bytes), "sample.csv"),
            "target_column": "target",
            "task_type": "classification",
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert ok_resp.status_code == 200
    assert b"sample.csv" in ok_resp.data

    hist_resp = client.get("/history")
    assert hist_resp.status_code == 200
    assert b"sample.csv" in hist_resp.data
