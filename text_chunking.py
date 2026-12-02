
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Locate and read our HR policy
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

# Step 3: Configure the text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)

# Step 4: Split our document
chunks = text_splitter.split_documents([document])

# Step 5: Inspect the resulting chunks
print("\nOriginal Document Characters:", len(document.page_content))
print("Total Chunks Created:", len(chunks))

for index, chunk in enumerate(chunks, start=1):
    print(f"\n{'=' * 50}")
    print(f"CHUNK {index}")
    print(f"{'=' * 50}")
    print("Characters:", len(chunk.page_content))
    print("Metadata:", chunk.metadata)
    print("\nContent:\n")
    print(chunk.page_content)
