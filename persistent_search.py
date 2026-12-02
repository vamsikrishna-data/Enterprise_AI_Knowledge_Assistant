
from pathlib import Path
import json

import faiss
import numpy as np
from langchain_ollama import OllamaEmbeddings

# 1. Locate saved files
BASE_DIR = Path(__file__).resolve().parent

index_path = BASE_DIR / "faiss_index.bin"
chunks_path = BASE_DIR / "document_chunks.json"

# 2. Check saved files exist
if not index_path.exists() or not chunks_path.exists():
    raise FileNotFoundError(
        "Saved FAISS index or document chunks are missing."
    )

# 3. Load saved FAISS index
index = faiss.read_index(str(index_path))

# 4. Load saved document chunks
with open(chunks_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

# 5. Verify index and chunks match
if index.ntotal != len(chunks):
    raise ValueError(
        "FAISS vectors and document chunks do not match!"
    )

print("Saved FAISS index loaded successfully!")
print("Total vectors:", index.ntotal)
print("Total document chunks:", len(chunks))

# 6. Initialize the same embedding model
embeddings = OllamaEmbeddings(model="nomic-embed-text")

if index.d != 768:
    raise ValueError("Unexpected embedding dimensions.")

# 7. Accept a question
question = input("\nAsk a question: ").strip()

if not question:
    raise ValueError("Question cannot be empty.")

# 8. Generate only the question embedding
query_vector = np.asarray(
    embeddings.embed_query(question),
    dtype="float32"
).reshape(1, -1)

faiss.normalize_L2(query_vector)

# 9. Search the existing index
scores, indices = index.search(query_vector, k=3)

# 10. Display matching document chunks
print("\nTOP MATCHING DOCUMENTS:")

for rank, (score, idx) in enumerate(
    zip(scores[0], indices[0]), start=1
):
    if idx == -1:
        continue

    chunk = chunks[int(idx)]

    print("\n" + "=" * 50)
    print(f"RESULT {rank}")
    print("=" * 50)

    print("Similarity Score:", round(float(score), 4))
    print("Source:", chunk["metadata"]["source"])
    print("\nContent:")
    print(chunk["content"])
