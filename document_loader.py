
from pathlib import Path
from langchain_core.documents import Document

# Step 1: Locate the document
BASE_DIR = Path(__file__).resolve().parent
file_path = BASE_DIR / "data" / "hr_policy.txt"

# Step 2: Read the text using Python
text = file_path.read_text(encoding="utf-8")

# Step 3: Create a LangChain Document
document = Document(
    page_content=text,
    metadata={
        "source": str(file_path),
        "file_name": file_path.name,
        "document_type": "HR Policy"
    }
)

# Step 4: Store the document in a list
documents = [document]

# Step 5: Inspect the document
print("\nTotal Documents Loaded:", len(documents))

for index, doc in enumerate(documents, start=1):
    print(f"\nDocument {index}")
    print("\nDocument Type:", type(doc))
    print("\nMetadata:", doc.metadata)
    print("\nTotal Characters:", len(doc.page_content))
    print("\nPage Content:\n")
    print(doc.page_content)
