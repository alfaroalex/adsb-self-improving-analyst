"""Memory of past questions: embeddings for novelty and duplicate detection.

Each question is embedded (EmbeddingGemma on the local GPU) and stored in the
questions table. Novelty = 1 - (highest cosine similarity to any earlier
question in this run). Brute force over a few thousand vectors takes
milliseconds, so no vector index is needed.
"""
import numpy as np

from sia import llm

PREFIX = "task: sentence similarity | query: "   # EmbeddingGemma's prompt for similarity tasks
DUPLICATE_SIM = 0.92


def embed(text: str) -> list[float]:
    # Questions are capped at 400 chars by the schema; the cut is a guard for the embedding server's batch.
    v = np.asarray(llm.embed([PREFIX + text[:1500]])[0], dtype=np.float32)
    return (v / (np.linalg.norm(v) or 1.0)).tolist()


def novelty(con, vec: list[float]) -> tuple[float, str | None]:
    """(novelty in [0, 1], q_id of the most similar earlier question)."""
    rows = con.execute("SELECT q_id, embedding FROM questions WHERE embedding IS NOT NULL").fetchall()
    if not rows:
        return 1.0, None
    mat = np.asarray([r[1] for r in rows], dtype=np.float32)
    sims = mat @ np.asarray(vec, dtype=np.float32)
    i = int(np.argmax(sims))
    return round(float(max(0.0, 1.0 - sims[i])), 4), rows[i][0]


def recent_about(con, subject: str, limit: int = 5) -> list[str]:
    return [r[0] for r in con.execute(
        "SELECT q.text FROM questions q JOIN observations o USING (obs_id) WHERE o.subject = ? "
        "ORDER BY q.asked_at DESC LIMIT ?", [subject, limit]).fetchall()]
