
from pathlib import Path
import json

import faiss
import numpy as np

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Locate saved index and chunks
BASE_DIR = Path(__file__).resolve().parent

index_path = BASE_DIR / "faiss_index.bin"
chunks_path = BASE_DIR / "document_chunks.json"

# 2. Check files exist
if not index_path.exists() or not chunks_path.exists():
    raise FileNotFoundError(
        "Saved index or chunks missing. Run rag_demo.py first."
    )

# 3. Load saved FAISS index and chunks
index = faiss.read_index(str(index_path))

with open(chunks_path, "r", encoding="utf-8") as file:
    chunks = json.load(file)

if index.ntotal != len(chunks):
    raise ValueError("FAISS index and chunks do not match.")

print("Persistent RAG storage loaded successfully!")
print("Stored document vectors:", index.ntotal)

# 4. Initialize models
embeddings = OllamaEmbeddings(model="nomic-embed-text")

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

# 5. Create grounded prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an enterprise HR assistant. "
        "Answer using only the provided context. "
        "If the answer is unavailable, say "
        "'I could not find that information in the provided documents.' "
        "Do not invent information. "
        "Include the source filename in your answer."
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion:\n{question}"
    )
])

chain = prompt | llm | StrOutputParser()

# 6. Accept user question
question = input("\nAsk your HR question: ").strip()

if not question:
    raise ValueError("Question cannot be empty.")

# 7. Generate only the question embedding
query_vector = np.asarray(
    embeddings.embed_query(question),
    dtype="float32"
).reshape(1, -1)

if query_vector.shape[1] != index.d:
    raise ValueError("Embedding dimensions do not match.")

faiss.normalize_L2(query_vector)

# 8. Retrieve top 3 chunks
scores, indices = index.search(query_vector, k=3)

retrieved_chunks = [
    chunks[int(i)]
    for i in indices[0]
    if i != -1
]

# 9. Prepare context
context = "\n\n".join(
    f"[Source: {chunk['metadata']['source']}]\n"
    f"{chunk['content']}"
    for chunk in retrieved_chunks
)

# 10. Generate answer
answer = chain.invoke({
    "context": context,
    "question": question
})

print("\nQUESTION:")
print(question)

print("\nAI ANSWER:")
print(answer)

print("\nRETRIEVED SOURCES:")
for chunk in retrieved_chunks:
    print("-", chunk["metadata"]["source"])
