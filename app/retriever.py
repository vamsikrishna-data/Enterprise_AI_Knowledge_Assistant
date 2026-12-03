
from pathlib import Path
import json

import faiss
import numpy as np
from langchain_ollama import OllamaEmbeddings


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent


# 1. Load persistent knowledge base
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


# 2. Search relevant documents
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


# 3. Test multi-document retrieval
if __name__ == "__main__":

    print("\nENTERPRISE RETRIEVAL TEST")
    print("=" * 50)

    index, chunks = load_knowledge_base()

    print(f"Loaded vectors: {index.ntotal}")
    print(f"Loaded chunks: {len(chunks)}")
    print(f"Embedding dimensions: {index.d}")

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    test_cases = [
        {
            "department": "HR",
            "question": (
                "How many days of paid annual leave "
                "do employees receive?"
            ),
            "expected_source": "hr_policy.txt",
            "expected_chunk": 2
        },
        {
            "department": "IT",
            "question": (
                "What are the employee password requirements?"
            ),
            "expected_source": "it_policy.txt",
            "expected_chunk": 9
        },
        {
            "department": "Security",
            "question": (
                "How often must employees complete "
                "security awareness training?"
            ),
            "expected_source": "security_policy.pdf",
            "expected_chunk": 20
        },
        {
            "department": "Travel",
            "question": (
                "What is the maximum travel advance "
                "employees can request?"
            ),
            "expected_source": "travel_policy.pdf",
            "expected_chunk": 27
        }
    ]

    top1_hits = 0
    top3_hits = 0

    for test in test_cases:

        print("\n" + "=" * 50)
        print(f"DEPARTMENT: {test['department']}")
        print(f"Question: {test['question']}")
        print(f"Expected source: {test['expected_source']}")
        print(f"Expected chunk: {test['expected_chunk']}")

        results = search_documents(
            question=test["question"],
            index=index,
            chunks=chunks,
            embeddings=embeddings,
            k=3
        )

        for rank, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print(f"\nRank: {rank}")
            print(f"Score: {result['score']:.4f}")
            print(f"Source: {metadata['source']}")
            print(f"Chunk ID: {metadata.get('chunk_id')}")

            if "page" in metadata:
                print(f"PDF page: {metadata['page']}")

            print(f"Content:\n{result['content']}")
            print("-" * 50)

        matches = [
            result["metadata"]["source"]
            == test["expected_source"]
            and result["metadata"].get("chunk_id")
            == test["expected_chunk"]
            for result in results
        ]

        top1_match = bool(matches and matches[0])
        top3_match = any(matches)

        if top1_match:
            top1_hits += 1

        if top3_match:
            top3_hits += 1

        print(f"\nTop-1 match: {top1_match}")
        print(f"Top-3 match: {top3_match}")

    total_tests = len(test_cases)

    print("\nRETRIEVAL EVALUATION SUMMARY")
    print("=" * 50)

    print(f"Total tests: {total_tests}")
    print(f"Top-1 hits: {top1_hits}/{total_tests}")
    print(f"Top-3 hits: {top3_hits}/{total_tests}")

    print(
        f"Hit Rate@1: "
        f"{top1_hits / total_tests * 100:.1f}%"
    )

    print(
        f"Hit Rate@3: "
        f"{top3_hits / total_tests * 100:.1f}%"
    )
