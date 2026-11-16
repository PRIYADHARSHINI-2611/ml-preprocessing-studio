"""Retrieval-Augmented Generation (RAG) knowledge base service.

Loads markdown best-practice guides from knowledge_base/, splits them into
clean topical chunks, and retrieves the highest-scoring chunks for any query
using Gemini embeddings (when configured) or deterministic TF-IDF cosine search.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


# Loads all markdown guides from knowledge_base/ and splits them by markdown
# headings so retrieval returns focused, self-contained best-practice chunks.
def load_knowledge_chunks(kb_dir: str) -> list[dict[str, str]]:
    """Read markdown files in kb_dir and split each section into a searchable chunk."""
    kb_path = Path(kb_dir)
    if not kb_path.is_dir():
        return []

    chunks: list[dict[str, str]] = []
    for md_file in sorted(kb_path.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        sections = content.split("\n## ")
        doc_title = md_file.stem.replace("_", " ").title()

        for idx, raw_section in enumerate(sections):
            text = raw_section.strip()
            if not text:
                continue
            lines = text.splitlines()
            heading = lines[0].lstrip("# ").strip() if lines else doc_title
            body = "\n".join(lines[1:]).strip() if len(lines) > 1 else text
            full_chunk = f"{heading}\n{body}".strip()
            chunks.append(
                {
                    "id": f"{md_file.name}#{idx}",
                    "source": md_file.name,
                    "title": heading,
                    "text": full_chunk,
                }
            )
    return chunks


# Attempts to embed texts using Google Gemini embedding model (gemini-embedding-2),
# returning None cleanly if no API key is present or an API request fails.
def embed_with_gemini(texts: list[str], api_key: str, model: str) -> np.ndarray | None:
    """Compute dense embeddings via google-genai SDK or return None on fallback."""
    if not api_key or not texts:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        response = client.models.embed_content(model=model, contents=texts)
        vectors = [emb.values for emb in response.embeddings]
        return np.asarray(vectors, dtype=np.float32)
    except Exception as exc:
        logger.warning("Gemini embedding unavailable, falling back to TF-IDF RAG: %s", exc)
        return None


# Retrieves the top-K most relevant knowledge base chunks for a user question or
# dataset issue using Gemini embeddings when available or TF-IDF cosine search.
class RAGRetriever:
    """In-memory vector retriever over markdown preprocessing best-practice guides."""

    def __init__(self, kb_dir: str, api_key: str = "", embedding_model: str = "gemini-embedding-2"):
        self.kb_dir = kb_dir
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        self.embedding_model = embedding_model
        self.chunks = load_knowledge_chunks(kb_dir)
        self._tfidf_vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix: Any = None
        self._gemini_matrix: np.ndarray | None = None
        self._build_index()

    # Builds fast local TF-IDF index at startup and defers optional Gemini embeddings.
    def _build_index(self) -> None:
        """Index loaded knowledge chunks with TF-IDF for instant local retrieval."""
        if not self.chunks:
            return
        corpus = [c["text"] for c in self.chunks]
        self._tfidf_vectorizer = TfidfVectorizer(stop_words="english")
        self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(corpus)
        self._gemini_attempted = False

    # Returns top_k matching chunks ranked by cosine similarity along with score
    # and retrieval backend label ('gemini-embedding' or 'tfidf-local').
    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Retrieve top_k relevant knowledge base chunks for a natural-language query."""
        if not self.chunks or not query.strip():
            return []

        if self.api_key and not self._gemini_attempted:
            self._gemini_attempted = True
            self._gemini_matrix = embed_with_gemini(
                [c["text"] for c in self.chunks],
                api_key=self.api_key,
                model=self.embedding_model,
            )

        scores: np.ndarray | None = None
        backend = "tfidf-local"

        if self._gemini_matrix is not None and self.api_key:
            query_vec = embed_with_gemini(
                [query], api_key=self.api_key, model=self.embedding_model
            )
            if query_vec is not None:
                scores = cosine_similarity(query_vec, self._gemini_matrix).flatten()
                backend = "gemini-embedding"

        if scores is None and self._tfidf_vectorizer is not None:
            query_tfidf = self._tfidf_vectorizer.transform([query])
            scores = cosine_similarity(query_tfidf, self._tfidf_matrix).flatten()

        if scores is None:
            return []

        top_indices = np.argsort(scores)[::-1][:top_k]
        results: list[dict[str, Any]] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "source": chunk["source"],
                    "title": chunk["title"],
                    "text": chunk["text"],
                    "score": round(float(scores[int(idx)]), 4),
                    "backend": backend,
                }
            )
        return results
