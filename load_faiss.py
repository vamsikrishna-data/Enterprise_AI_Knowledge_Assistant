
from pathlib import Path
import faiss

# Step 1: Find the saved FAISS index
BASE_DIR = Path(__file__).resolve().parent

index_path = BASE_DIR / "faiss_index.bin"

# Step 2: Check whether the file exists
if not index_path.exists():
    print("FAISS index file not found!")
    raise SystemExit(1)

# Step 3: Load the saved index
index = faiss.read_index(str(index_path))

# Step 4: Display index information
print("FAISS index loaded successfully!")
print("Total vectors:", index.ntotal)
print("Vector dimensions:", index.d)
