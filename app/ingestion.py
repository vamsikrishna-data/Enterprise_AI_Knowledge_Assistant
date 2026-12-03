import json
import shutil
from pathlib import Path
from langchain_core.documents import Document
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
from langchain_ollama import OllamaEmbeddings
import faiss


# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# 2. Define supported file formats
SUPPORTED_EXTENSIONS = {".txt", ".pdf"}


# 3. Discover supported documents
def discover_documents():

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Data directory not found: {DATA_DIR}"
        )

    files = sorted([
        file
        for file in DATA_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in SUPPORTED_EXTENSIONS
    ])

    return files


# 4. Load a TXT document
def load_txt_document(file_path):

    content = file_path.read_text(
        encoding="utf-8-sig"
    ).strip()

    if not content:
        raise ValueError(
            f"Empty document: {file_path.name}"
        )

    document = Document(
        page_content=content,
        metadata={
            "source": file_path.name,
            "file_type": "txt"
        }
    )

    return document



# 5. Load a PDF document
def load_pdf_document(file_path):

    reader = PdfReader(file_path)

    documents = []

    total_pages = len(reader.pages)

    if total_pages == 0:
        raise ValueError(
            f"PDF contains no pages: {file_path.name}"
        )

    for page_number, page in enumerate(
        reader.pages, start=1
    ):

        content = (page.extract_text() or "").strip()

        # Reject pages without extractable text
        if not content:
            raise ValueError(
                f"No extractable text on page "
                f"{page_number} of {file_path.name}. "
                f"The page may be blank or scanned."
            )

        document = Document(
            page_content=content,
            metadata={
                "source": file_path.name,
                "file_type": "pdf",
                "page": page_number,
                "total_pages": total_pages
            }
        )

        documents.append(document)

    # Validate that every page was loaded
    if len(documents) != total_pages:
        raise ValueError(
            f"PDF page count mismatch: {file_path.name}"
        )

    return documents


# 6. Load all supported documents
def load_all_documents():

    files = discover_documents()

    if not files:
        raise ValueError(
            "No supported documents found in the data directory."
        )

    all_documents = []
    failed_files = []

    print(f"\nDiscovered documents: {len(files)}")

    for file in files:

        try:

            if file.suffix.lower() == ".txt":

                document = load_txt_document(file)
                all_documents.append(document)

                print(f"Loaded TXT: {file.name}")

            elif file.suffix.lower() == ".pdf":

                documents = load_pdf_document(file)
                all_documents.extend(documents)

                print(
                    f"Loaded PDF: {file.name} "
                    f"({len(documents)} pages)"
                )

        except Exception as error:

            failed_files.append(file.name)

            print(
                f"Error loading {file.name}: {error}"
            )

    print(f"\nFailed files: {len(failed_files)}")

    # Abort ingestion if any discovered document fails
    if failed_files:

        failed_names = ", ".join(failed_files)

        raise RuntimeError(
            f"Ingestion aborted. Failed documents: "
            f"{failed_names}. "
            f"Existing knowledge base remains unchanged."
        )

    if not all_documents:
        raise ValueError("No readable documents found.")

    print("\nAll discovered documents loaded successfully.")

    return all_documents




# 7. Split documents into chunks
def chunk_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No document chunks generated.")

    for chunk_id, chunk in enumerate(chunks, start=1):

        chunk.metadata["chunk_id"] = chunk_id

    return chunks



# 8. Generate document embeddings
def generate_embeddings(chunks):

    if not chunks:
        raise ValueError("No chunks available for embedding.")

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    print("\nGenerating document embeddings...")
    print(f"Chunks to embed: {len(texts)}")

    vectors = embeddings.embed_documents(texts)

    vectors = np.asarray(
        vectors,
        dtype="float32"
    )

    if vectors.ndim != 2:
        raise ValueError("Invalid embedding dimensions.")

    if vectors.shape[0] != len(chunks):
        raise ValueError(
            "Embedding count does not match chunk count."
        )

    if not np.isfinite(vectors).all():
        raise ValueError("Invalid numerical values in embeddings.")

    return vectors



# 9. Build a unified FAISS index
def build_index(vectors):

    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("Invalid embedding matrix.")

    vectors = np.array(
        vectors,
        dtype="float32",
        order="C",
        copy=True
    )

    if not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding values.")

    norms = np.linalg.norm(vectors, axis=1)

    if np.any(norms == 0):
        raise ValueError("Zero-length embedding detected.")

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(vectors)

    # Determine embedding dimensions
    dimension = vectors.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatIP(dimension)

    # Add all document vectors
    index.add(vectors)

    # Validate index
    if index.ntotal != vectors.shape[0]:
        raise ValueError(
            "FAISS vector count does not match embedding count."
        )

    return index


# 10. Save the persistent knowledge base
def save_knowledge_base(index, chunks):

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS index and document chunks do not match."
        )

    index_path = BASE_DIR / "faiss_index.bin"
    chunks_path = BASE_DIR / "document_chunks.json"

    # Temporary file paths
    temp_index_path = BASE_DIR / "faiss_index.bin.tmp"
    temp_chunks_path = BASE_DIR / "document_chunks.json.tmp"

    # Backup file paths
    backup_index_path = BASE_DIR / "faiss_index.bin.bak"
    backup_chunks_path = BASE_DIR / "document_chunks.json.bak"

    # Check whether an existing knowledge base is available
    index_exists = index_path.exists()
    chunks_exist = chunks_path.exists()

    if index_exists != chunks_exist:
        raise RuntimeError(
            "Existing knowledge base is incomplete. "
            "Manual recovery is required."
        )

    existing_knowledge_base = index_exists and chunks_exist

    # Convert Document objects into dictionaries
    chunk_data = [
        {
            "content": chunk.page_content,
            "metadata": chunk.metadata
        }
        for chunk in chunks
    ]

    try:

        # Stage the new FAISS index
        faiss.write_index(
            index,
            str(temp_index_path)
        )

        # Stage the new document chunks
        with open(
            temp_chunks_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                chunk_data,
                file,
                indent=4,
                ensure_ascii=False
            )

        # Validate the temporary knowledge base
        saved_index = faiss.read_index(
            str(temp_index_path)
        )

        with open(
            temp_chunks_path,
            "r",
            encoding="utf-8"
        ) as file:

            saved_chunks = json.load(file)

        if saved_index.ntotal != len(saved_chunks):
            raise ValueError(
                "Saved knowledge base validation failed."
            )

        if saved_index.d != index.d:
            raise ValueError(
                "Saved index dimensions do not match."
            )

        if saved_chunks != chunk_data:
            raise ValueError(
                "Saved chunk content does not match."
            )

        print("\nTemporary knowledge base validated.")

        # Back up the existing knowledge base
        if existing_knowledge_base:

            shutil.copy2(
                index_path,
                backup_index_path
            )

            shutil.copy2(
                chunks_path,
                backup_chunks_path
            )

            print("Existing knowledge base backed up.")

        # Publish the new knowledge base
        try:

            temp_index_path.replace(index_path)
            temp_chunks_path.replace(chunks_path)

        except Exception as publish_error:

            print(
                f"\nKnowledge base publication failed: "
                f"{publish_error}"
            )

            try:

                if existing_knowledge_base:

                    shutil.copy2(
                        backup_index_path,
                        index_path
                    )

                    shutil.copy2(
                        backup_chunks_path,
                        chunks_path
                    )

                    print(
                        "Rollback successful. "
                        "Previous knowledge base restored."
                    )

                else:

                    index_path.unlink(missing_ok=True)
                    chunks_path.unlink(missing_ok=True)

                    print(
                        "Incomplete initial knowledge base removed."
                    )

            except Exception as rollback_error:

                raise RuntimeError(
                    "Rollback failed. "
                    "Manual recovery is required."
                ) from rollback_error

            raise RuntimeError(
                "Knowledge base publication aborted."
            ) from publish_error

    finally:

        # Remove leftover temporary files
        temp_index_path.unlink(missing_ok=True)
        temp_chunks_path.unlink(missing_ok=True)

    print("\nKNOWLEDGE BASE SAVED")
    print("=" * 45)

    print(f"FAISS index: {index_path.name}")
    print(f"Index file size: {index_path.stat().st_size} bytes")

    print(f"Document chunks: {chunks_path.name}")
    print(f"JSON file size: {chunks_path.stat().st_size} bytes")

    print(f"Saved vectors: {saved_index.ntotal}")
    print(f"Saved chunks: {len(saved_chunks)}")
    print(f"Embedding dimensions: {saved_index.d}")

    print("\nKnowledge base validation successful.")


# 11. Execute complete ingestion pipeline
if __name__ == "__main__":

    print("\nENTERPRISE DOCUMENT INGESTION")
    print("=" * 45)

    documents = load_all_documents()

    chunks = chunk_documents(documents)

    vectors = generate_embeddings(chunks)

    print("\nBuilding unified FAISS index...")

    index = build_index(vectors)

    print("\nSaving enterprise knowledge base...")

    save_knowledge_base(index, chunks)

    print("\nINGESTION COMPLETED SUCCESSFULLY")
    print("=" * 45)

    print(f"Source files: {len({d.metadata['source'] for d in documents})}")
    print(f"Document objects: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Indexed vectors: {index.ntotal}")
    print(f"Embedding dimensions: {index.d}")
