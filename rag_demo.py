
from pathlib import Path

import faiss
import numpy as np

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama

# 1. Load the document
BASE_DIR = Path(__file__).resolve().parent
file_path = BASE_DIR / "data" / "hr_policy.txt"

text = file_path.read_text(encoding="utf-8")

document = Document(
    page_content=text,
    metadata={"source": file_path.name}
)

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)

chunks = splitter.split_documents([document])

import json

# Save document chunks and metadata
chunks_path = BASE_DIR / "document_chunks.json"

chunks_data = []

for chunk in chunks:
    chunks_data.append({
        "content": chunk.page_content,
        "metadata": chunk.metadata
    })

with open(chunks_path, "w", encoding="utf-8") as file:
    json.dump(chunks_data, file, indent=4, ensure_ascii=False)

print("Document chunks saved successfully!")
print("Total saved chunks:", len(chunks_data))

# 3. Generate document embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")

vectors = np.asarray(
    embeddings.embed_documents(
        [chunk.page_content for chunk in chunks]
    ),
    dtype="float32"
)

faiss.normalize_L2(vectors)

# 4. Build FAISS index
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)

# Save the FAISS index to disk
index_path = BASE_DIR / "faiss_index.bin"

faiss.write_index(index, str(index_path))

print(f"FAISS index saved to: {index_path}")

# 5. Ask a question
question = input("\nAsk a question about the HR policy: ").strip()

if not question:
    print("Please enter a valid question.")
    raise SystemExit(1)

# 6. Retrieve relevant chunks
query_vector = np.asarray(
    embeddings.embed_query(question),
    dtype="float32"
).reshape(1, -1)

faiss.normalize_L2(query_vector)

scores, indices = index.search(query_vector, k=3)

retrieved_chunks = [
    chunks[int(i)]
    for i in indices[0]
    if i != -1
]

# 7. Prepare retrieved context
context = "\n\n".join(
    f"[Source: {chunk.metadata['source']}]\n"
    f"{chunk.page_content}"
    for chunk in retrieved_chunks
)

# 8. Create a grounded prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an enterprise HR assistant. "
        "Answer using only the provided context. "
        "If the context does not contain the answer, "
        "say 'I could not find that information in the provided documents.' "
        "Do not invent policies or benefits. "
        "Include the source filename in your answer."
    ),
    (
        "human",
        "Context:\n{context}\n\nQuestion:\n{question}"
    )
])

# 9. Connect to Qwen
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

chain = prompt | llm | StrOutputParser()

# 10. Generate an answer
answer = chain.invoke({
    "context": context,
    "question": question
})

print("\nUSER QUESTION:")
print(question)

print("\nRETRIEVED CONTEXT:")
print(context)

print("\nAI ANSWER:")
print(answer)
