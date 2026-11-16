"""Gemini explainability service with RAG grounding and rule-based fallback.

Uses Google Gemini (gemini-4-hydrogen) via the official google-genai SDK to
answer 'Why this technique?', generate natural-language dataset summaries, and
power the 'Ask about your dataset' chat box. Falls back cleanly whenever the
GEMINI_API_KEY is absent or an API call fails.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from services.rag_service import RAGRetriever

logger = logging.getLogger(__name__)


# Formats retrieved RAG markdown chunks into a readable reference context block
# for Gemini prompts and offline fallback explanations.
def format_rag_context(chunks: list[dict[str, Any]]) -> str:
    """Combine retrieved knowledge chunks into a structured context string."""
    if not chunks:
        return "No additional knowledge-base documents retrieved."
    parts = [f"[{c['source']} — {c['title']}]\n{c['text']}" for c in chunks]
    return "\n\n".join(parts)


# Builds a compact JSON-free text snapshot of dataset metrics and recommendations
# so Gemini answers stay grounded in the user's actual uploaded CSV statistics.
def build_dataset_context(
    profile: dict[str, Any], recommendations: list[dict[str, Any]]
) -> str:
    """Summarize key profile facts and top recommendations for LLM prompts."""
    lines = [
        f"Dataset: {profile.get('filename')} ({profile.get('row_count')} rows, {profile.get('column_count')} columns)",
        f"Target column: {profile.get('target_column') or 'None'} | Task: {profile.get('task_type', 'none')}",
        f"Duplicate rows: {profile.get('duplicate_count', 0)} | Overall missing cells: {profile.get('overall_missing_pct', 0)}%",
    ]
    if profile.get("high_correlation_pairs"):
        pair_strs = [
            f"{p['column_a']}~{p['column_b']} ({p['correlation']})"
            for p in profile["high_correlation_pairs"][:5]
        ]
        lines.append("High correlations (>0.9): " + ", ".join(pair_strs))
    if profile.get("target_imbalance"):
        lines.append("Target balance: " + profile["target_imbalance"].get("message", ""))

    lines.append("Column summary:")
    for col in profile.get("columns", [])[:25]:
        warn = ", ".join(w["label"] for w in col.get("warnings", [])) or "OK"
        lines.append(
            f"- {col['name']} ({col['dtype']}, missing={col['missing_pct']}%, unique={col['unique_count']}, flags={warn})"
        )

    lines.append("Recommendations:")
    for rec in recommendations[:25]:
        lines.append(
            f"- {rec.get('column') or 'Dataset'}: {rec.get('selected_technique')} [{rec.get('status')}] ({rec.get('issue')})"
        )
    return "\n".join(lines)


# Calls Google Gemini using the google-genai SDK with the configured API key,
# returning None on any error so callers smoothly switch to rule-based fallback.
def call_gemini_text(
    prompt: str,
    system_instruction: str,
    api_key: str,
    model: str = "gemini-4-hydrogen",
) -> str | None:
    """Invoke Gemini generate_content safely and return text or None."""
    if not api_key:
        return None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
            ),
        )
        text = getattr(response, "text", None)
        return text.strip() if text else None
    except Exception as exc:
        logger.warning("Gemini API call failed; using rule-based fallback: %s", exc)
        return None


# Explains why a recommended preprocessing technique fits a specific column/issue,
# combining RAG best-practice chunks with Gemini or a deterministic fallback.
def explain_technique_with_rag(
    retriever: RAGRetriever,
    recommendation: dict[str, Any],
    profile: dict[str, Any],
    api_key: str = "",
    model: str = "gemini-4-hydrogen",
) -> dict[str, Any]:
    """Answer 'Why this technique?' grounded in knowledge_base/ chunks."""
    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    col_name = recommendation.get("column") or "Dataset"
    technique = recommendation.get("selected_technique", "")
    issue = recommendation.get("issue", "")
    query = f"{technique} {issue} {recommendation.get('step_category', '')}"
    rag_chunks = retriever.retrieve(query, top_k=2)
    rag_context = format_rag_context(rag_chunks)

    prompt = (
        f"Explain clearly to an ML beginner why '{technique}' is recommended for '{col_name}' "
        f"given issue: '{issue}'.\n"
        f"Dataset: {profile.get('filename')} ({profile.get('row_count')} rows).\n"
        f"Base rule reason: {recommendation.get('reason')}\n\n"
        f"Best-practice references:\n{rag_context}\n\n"
        "Keep the explanation concise (3-5 sentences), practical, and mention data leakage safety where relevant."
    )
    ai_text = call_gemini_text(
        prompt=prompt,
        system_instruction="You are an expert machine learning data engineer teaching beginners.",
        api_key=resolved_key,
        model=model,
    )

    if ai_text:
        return {
            "explanation": ai_text,
            "source": "gemini+rag",
            "references": [{"title": c["title"], "source": c["source"]} for c in rag_chunks],
        }

    # Deterministic rule-based + RAG fallback when Gemini key is absent or unavailable.
    snippet = rag_chunks[0]["text"] if rag_chunks else ""
    fallback = f"{recommendation.get('reason', '')}"
    if snippet:
        fallback = f"{fallback}\n\nBest-practice note ({rag_chunks[0]['title']}): {snippet}"
    return {
        "explanation": fallback.strip(),
        "source": "rule-based+rag",
        "references": [{"title": c["title"], "source": c["source"]} for c in rag_chunks],
    }


# Generates a natural-language executive summary of the dataset and applied steps
# for both the UI dashboard and the PDF report, with a rule-based fallback.
def generate_dataset_summary(
    retriever: RAGRetriever,
    profile: dict[str, Any],
    recommendations: list[dict[str, Any]],
    api_key: str = "",
    model: str = "gemini-4-hydrogen",
) -> dict[str, Any]:
    """Generate a natural-language dataset summary grounded in profile stats and RAG."""
    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    dataset_ctx = build_dataset_context(profile, recommendations)
    rag_chunks = retriever.retrieve("missing values leakage outliers encoding scaling", top_k=2)

    prompt = (
        "Write a clear, concise 2-paragraph summary of this dataset's quality issues and the "
        "recommended preprocessing plan for an ML engineering report:\n\n"
        f"{dataset_ctx}\n\n"
        f"Reference principles:\n{format_rag_context(rag_chunks)}"
    )
    ai_text = call_gemini_text(
        prompt=prompt,
        system_instruction="You are a senior ML engineer writing an executive dataset preparation summary.",
        api_key=resolved_key,
        model=model,
    )
    if ai_text:
        return {"summary": ai_text, "source": "gemini+rag"}

    # Rule-based summary fallback
    flagged = [c["name"] for c in profile.get("columns", []) if c.get("has_warning")]
    accepted_count = sum(1 for r in recommendations if r.get("status") != "rejected")
    fallback = (
        f"Dataset '{profile.get('filename')}' contains {profile.get('row_count')} rows and "
        f"{profile.get('column_count')} columns ({profile.get('overall_missing_pct')}% overall missing values, "
        f"{profile.get('duplicate_count')} duplicate rows). "
        f"{len(flagged)} column(s) triggered quality flags"
        + (f": {', '.join(flagged[:6])}." if flagged else ".")
        + f" The preprocessing plan includes {accepted_count} active transformation step(s) "
        "fit strictly on the training split to prevent data leakage."
    )
    return {"summary": fallback, "source": "rule-based"}


# Answers user questions in the 'Ask about your dataset' chat widget using profile
# facts + RAG knowledge base chunks, falling back gracefully when offline.
def answer_dataset_question(
    question: str,
    retriever: RAGRetriever,
    profile: dict[str, Any],
    recommendations: list[dict[str, Any]],
    api_key: str = "",
    model: str = "gemini-4-hydrogen",
) -> dict[str, Any]:
    """Answer a free-form user question about the uploaded dataset and pipeline."""
    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    rag_chunks = retriever.retrieve(question, top_k=3)
    dataset_ctx = build_dataset_context(profile, recommendations)
    rag_ctx = format_rag_context(rag_chunks)

    prompt = (
        f"User question: {question}\n\n"
        f"Dataset context:\n{dataset_ctx}\n\n"
        f"Preprocessing best practices:\n{rag_ctx}\n\n"
        "Answer accurately referencing the exact column names and counts from the dataset context."
    )
    ai_text = call_gemini_text(
        prompt=prompt,
        system_instruction="You are a helpful ML Preprocessing Studio assistant. Never invent columns or statistics.",
        api_key=resolved_key,
        model=model,
    )
    if ai_text:
        return {
            "answer": ai_text,
            "source": "gemini+rag",
            "references": [{"title": c["title"], "source": c["source"]} for c in rag_chunks],
        }

    # Intelligent rule-based fallback referencing actual column matches + top RAG excerpt.
    lower_q = question.lower()
    matched_cols = [
        c for c in profile.get("columns", []) if c["name"].lower() in lower_q
    ]
    parts: list[str] = []
    if matched_cols:
        for col in matched_cols[:3]:
            warn = ", ".join(w["label"] for w in col.get("warnings", [])) or "No warnings"
            parts.append(
                f"Column '{col['name']}' ({col['dtype']}): {col['missing_count']} missing "
                f"({col['missing_pct']}%), {col['unique_count']} unique values. Flags: {warn}."
            )
    else:
        parts.append(
            f"Dataset '{profile.get('filename')}' has {profile.get('row_count')} rows, "
            f"{profile.get('column_count')} columns, {profile.get('duplicate_count')} duplicate rows, "
            f"and {profile.get('problem_column_count')} columns with warnings."
        )

    if rag_chunks:
        parts.append(f"Relevant guidance ({rag_chunks[0]['title']}):\n{rag_chunks[0]['text']}")

    return {
        "answer": "\n\n".join(parts),
        "source": "rule-based+rag",
        "references": [{"title": c["title"], "source": c["source"]} for c in rag_chunks],
    }
