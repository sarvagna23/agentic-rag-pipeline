from sentence_transformers import SentenceTransformer
from typing import List

# Load model once at module level — avoids reloading on every call
model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_text(text: str) -> List[float]:
    """Convert text to vector embedding."""
    embedding = model.encode(text, normalize_embeddings=True)
    return embedding.tolist()


def embed_batch(texts: List[str]) -> List[List[float]]:
    """Convert multiple texts to embeddings in one batch — faster than one by one."""
    embeddings = model.encode(texts, normalize_embeddings=True, batch_size=32)
    return embeddings.tolist()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split long text into overlapping chunks.
    overlap ensures context isn't lost at chunk boundaries —
    the last 50 chars of chunk N appear at the start of chunk N+1.
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap

    return chunks