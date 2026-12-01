"""Local TF-IDF Retrieval-Augmented Generation (RAG) Engine."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import KNOWLEDGE_BASE_DIR

RAG_LABEL = "LOCAL RAG — RETRIEVAL AND GROUNDED RESPONSE"


def load_knowledge_passages(kb_dir: Path = KNOWLEDGE_BASE_DIR) -> List[Dict[str, str]]:
    """Load and split local knowledge base text files into passages."""
    passages: List[Dict[str, str]] = []
    if not kb_dir.exists():
        return passages

    for path in sorted(kb_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        # Split on double newlines into coherent paragraphs
        chunks = [c.strip() for c in text.split("\n\n") if len(c.strip()) > 30]
        if not chunks:
            chunks = [text]
        for idx, chunk in enumerate(chunks):
            passages.append(
                {
                    "source": path.name,
                    "topic": path.stem.replace("_", " ").title(),
                    "passage_id": f"{path.stem}#{idx + 1}",
                    "text": chunk,
                }
            )
    return passages


def query_safety_knowledge(
    question: str, top_k: int = 3, kb_dir: Path = KNOWLEDGE_BASE_DIR
) -> Dict[str, Any]:
    """Retrieve top-k relevant safety passages via TF-IDF and build a grounded answer."""
    cleaned = question.strip()
    passages = load_knowledge_passages(kb_dir)

    if not cleaned or not passages:
        return {
            "question": cleaned,
            "label": RAG_LABEL,
            "answer": "No knowledge base documents or query text available to retrieve an answer.",
            "retrieved": [],
        }

    docs = [f"{p['topic']} {p['text']}" for p in passages]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(docs)
    q_vec = vectorizer.transform([cleaned])
    sims = cosine_similarity(q_vec, matrix).flatten()

    top_indices = sims.argsort()[::-1][:top_k]
    retrieved: List[Dict[str, Any]] = []
    for idx in top_indices:
        score = float(sims[idx])
        if score <= 0.01:
            continue
        item = dict(passages[idx])
        item["score"] = round(score, 4)
        retrieved.append(item)

    if not retrieved:
        return {
            "question": cleaned,
            "label": RAG_LABEL,
            "answer": (
                "No strongly matching safety guidance was found in the local knowledge base. "
                "Try asking about potholes, waterlogging, heavy rain, road debris, two-wheeler safety, or emergency actions."
            ),
            "retrieved": [],
        }

    # Construct grounded response strictly from retrieved passages (no fabricated LLM claims)
    bullet_points = []
    for r in retrieved:
        sentences = [s.strip() for s in r["text"].split(". ") if s.strip()]
        summary = ". ".join(sentences[:3])
        if not summary.endswith("."):
            summary += "."
        bullet_points.append(f"- **{r['topic']}** (`{r['source']}`, score `{r['score']}`): {summary}")

    answer = (
        "Based on the retrieved local road-safety knowledge base documents:\n\n"
        + "\n".join(bullet_points)
    )

    return {
        "question": cleaned,
        "label": RAG_LABEL,
        "answer": answer,
        "retrieved": retrieved,
    }
