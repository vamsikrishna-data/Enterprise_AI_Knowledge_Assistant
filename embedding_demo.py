
from pathlib import Path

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
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)

chunks = text_splitter.split_documents([document])

# Step 4: Initialize our local embedding model
embedding_model = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Step 5: Extract text from each chunk
chunk_texts = [chunk.page_content for chunk in chunks]

# Step 6: Generate embeddings
vectors = embedding_model.embed_documents(chunk_texts)

# Step 7: Inspect the results
print("\nTotal Chunks:", len(chunks))
print("Total Embeddings:", len(vectors))
print("Embedding Dimensions:", len(vectors[0]))

print("\nFirst Chunk:")
print(chunks[0].page_content)

print("\nFirst 10 Values of Its Embedding:")
print(vectors[0][:10])
