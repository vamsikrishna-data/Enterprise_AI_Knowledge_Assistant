
from pathlib import Path

import faiss
import numpy as np

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings

# Step 1: Read the HR policy
BASE_DIR = Path(__file__).resolve().parent
file_path = BASE_DIR / "data" / "hr_policy.txt"

text = file_path.read_text(encoding="utf-8")

# Step 2: Create a LangChain Document
document = Document(
    page_content=text,
    metadata={
        "source": str(file_path),
        "file_name": file_path.name,
        "document_type": "HR Policy"
    }
)

# Step 3: Split the document into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)

chunks = splitter.split_documents([document])

# Step 4: Generate embeddings locally
embedding_model = OllamaEmbeddings(
    model="nomic-embed-text"
)

chunk_texts = [chunk.page_content for chunk in chunks]
vectors = embedding_model.embed_documents(chunk_texts)

# Step 5: Convert embeddings to float32 arrays
vector_array = np.asarray(vectors, dtype="float32")

# Step 6: Normalize vectors for cosine similarity
faiss.normalize_L2(vector_array)

# Step 7: Create a FAISS index
dimensions = vector_array.shape[1]
index = faiss.IndexFlatIP(dimensions)

# Step 8: Add vectors to the index
index.add(vector_array)

print("Total Chunks:", len(chunks))
print("Vectors Stored in FAISS:", index.ntotal)
print("Vector Dimensions:", dimensions)

# Step 9: Create a user question
question = "What is the company's annual leave entitlement?"

# Step 10: Embed and normalize the question
query_vector = np.asarray(
    embedding_model.embed_query(question),
    dtype="float32"
).reshape(1, -1)

faiss.normalize_L2(query_vector)

# Step 11: Search for the top 3 matches
scores, indices = index.search(query_vector, k=3)

print("\nUser Question:", question)
print("\nTop 3 Matching Chunks:")

for rank, (score, chunk_index) in enumerate(
    zip(scores[0], indices[0]), start=1
):
    if chunk_index == -1:
        continue

    matched_chunk = chunks[int(chunk_index)]

    print(f"\n{'=' * 50}")
    print(f"RESULT {rank}")
    print(f"{'=' * 50}")
    print("Similarity Score:", round(float(score), 4))
    print("Source:", matched_chunk.metadata["file_name"])
    print("\nContent:\n")
    print(matched_chunk.page_content)
