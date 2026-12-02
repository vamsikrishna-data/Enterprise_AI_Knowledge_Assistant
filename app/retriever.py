
from pathlib import Path
import json

import faiss
import numpy as np


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent


def load_knowledge_base():
    """Load the saved FAISS index and document chunks."""

    index_path = BASE_DIR / "faiss_index.bin"
    chunks_path = BASE_DIR / "document_chunks.json"

    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(
            "Knowledge base files are missing."
        )

    index = faiss.read_index(str(index_path))

    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS index and document chunks do not match."
        )

    return index, chunks


def search_documents(question, index, chunks, embeddings, k=3):
    """Retrieve the most relevant document chunks."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    # Convert question into a vector
    query_vector = np.asarray(
        embeddings.embed_query(question),
        dtype="float32"
    ).reshape(1, -1)

    if query_vector.shape[1] != index.d:
        raise ValueError("Embedding dimensions do not match.")

    faiss.normalize_L2(query_vector)

    # Search saved document vectors
    scores, indices = index.search(
        query_vector,
        k=min(k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        chunk = chunks[int(idx)]

        results.append({
            "content": chunk["content"],
            "metadata": chunk["metadata"],
            "score": float(score)
        })

    return results
