
import unittest
import tempfile
import json

from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

from langchain_core.documents import Document

from app import ingestion


class TestKnowledgeBasePersistence(unittest.TestCase):

    # Create a small artificial knowledge base
    def create_test_knowledge_base(self, count, version):

        chunks = [
            Document(
                page_content=f"{version} document chunk {i + 1}",
                metadata={
                    "source": f"{version}_policy.txt",
                    "file_type": "txt",
                    "chunk_id": i + 1
                }
            )
            for i in range(count)
        ]

        vectors = np.eye(
            count,
            4,
            dtype="float32"
        )

        index = ingestion.build_index(vectors)

        return index, chunks


    # Test 1: Successful publication and backup
    def test_successful_publication_preserves_backup(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            test_base_dir = Path(temp_dir)

            with patch.object(
                ingestion,
                "BASE_DIR",
                test_base_dir
            ):

                # Create the original knowledge base
                old_index, old_chunks = (
                    self.create_test_knowledge_base(
                        count=2,
                        version="old"
                    )
                )

                ingestion.save_knowledge_base(
                    old_index,
                    old_chunks
                )

                index_path = (
                    test_base_dir / "faiss_index.bin"
                )

                chunks_path = (
                    test_base_dir / "document_chunks.json"
                )

                # Preserve original file contents
                original_index_bytes = index_path.read_bytes()
                original_chunks_bytes = chunks_path.read_bytes()

                # Create the new knowledge base
                new_index, new_chunks = (
                    self.create_test_knowledge_base(
                        count=3,
                        version="new"
                    )
                )

                ingestion.save_knowledge_base(
                    new_index,
                    new_chunks
                )

                # Load the active knowledge base
                active_index = faiss.read_index(
                    str(index_path)
                )

                active_chunks = json.loads(
                    chunks_path.read_text(
                        encoding="utf-8"
                    )
                )

                # Verify the new active knowledge base
                self.assertEqual(active_index.ntotal, 3)
                self.assertEqual(active_index.d, 4)
                self.assertEqual(len(active_chunks), 3)

                expected_chunks = [
                    {
                        "content": chunk.page_content,
                        "metadata": chunk.metadata
                    }
                    for chunk in new_chunks
                ]

                self.assertEqual(
                    active_chunks,
                    expected_chunks
                )

                # Verify active vector contents
                np.testing.assert_array_equal(
                    active_index.reconstruct_n(0, 3),
                    new_index.reconstruct_n(0, 3)
                )

                # Locate backup files
                backup_index_path = (
                    test_base_dir / "faiss_index.bin.bak"
                )

                backup_chunks_path = (
                    test_base_dir / "document_chunks.json.bak"
                )

                # Verify backup files exist
                self.assertTrue(backup_index_path.exists())
                self.assertTrue(backup_chunks_path.exists())

                # Verify original files were preserved exactly
                self.assertEqual(
                    backup_index_path.read_bytes(),
                    original_index_bytes
                )

                self.assertEqual(
                    backup_chunks_path.read_bytes(),
                    original_chunks_bytes
                )

                # Verify temporary files were removed
                self.assertFalse(
                    (test_base_dir / "faiss_index.bin.tmp").exists()
                )

                self.assertFalse(
                    (test_base_dir / "document_chunks.json.tmp").exists()
                )

                print("\nPublication and backup verified successfully.")


    # Test 2: Failed publication and rollback
    def test_failed_publication_restores_previous_version(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            test_base_dir = Path(temp_dir)

            with patch.object(
                ingestion,
                "BASE_DIR",
                test_base_dir
            ):

                # Create and publish the original knowledge base
                old_index, old_chunks = (
                    self.create_test_knowledge_base(
                        count=2,
                        version="old"
                    )
                )

                ingestion.save_knowledge_base(
                    old_index,
                    old_chunks
                )

                index_path = (
                    test_base_dir / "faiss_index.bin"
                )

                chunks_path = (
                    test_base_dir / "document_chunks.json"
                )

                # Preserve original file contents
                original_index_bytes = index_path.read_bytes()
                original_chunks_bytes = chunks_path.read_bytes()

                # Create the new knowledge base
                new_index, new_chunks = (
                    self.create_test_knowledge_base(
                        count=3,
                        version="new"
                    )
                )

                # Preserve the real Path.replace method
                original_replace = Path.replace

                # Record whether partial publication occurred
                failure_observed = []

                # Simulate failure during JSON publication
                def simulated_replace(source, target):

                    if source.name == "document_chunks.json.tmp":

                        # Confirm the new FAISS index is already active
                        partial_index = faiss.read_index(
                            str(index_path)
                        )

                        failure_observed.append(
                            partial_index.ntotal
                        )

                        raise PermissionError(
                            "Simulated JSON publication failure"
                        )

                    return original_replace(source, target)

                # Inject the controlled publication failure
                with patch.object(
                    Path,
                    "replace",
                    autospec=True,
                    side_effect=simulated_replace
                ):

                    with self.assertRaisesRegex(
                        RuntimeError,
                        "Knowledge base publication aborted"
                    ):

                        ingestion.save_knowledge_base(
                            new_index,
                            new_chunks
                        )

                # Verify that partial publication occurred
                self.assertEqual(failure_observed, [3])

                # Verify exact restoration of original files
                self.assertEqual(
                    index_path.read_bytes(),
                    original_index_bytes
                )

                self.assertEqual(
                    chunks_path.read_bytes(),
                    original_chunks_bytes
                )

                # Load the restored knowledge base
                restored_index = faiss.read_index(
                    str(index_path)
                )

                restored_chunks = json.loads(
                    chunks_path.read_text(
                        encoding="utf-8"
                    )
                )

                # Verify restored knowledge base consistency
                self.assertEqual(restored_index.ntotal, 2)
                self.assertEqual(len(restored_chunks), 2)
                self.assertEqual(restored_index.d, 4)

                # Verify temporary file cleanup
                self.assertFalse(
                    (test_base_dir / "faiss_index.bin.tmp").exists()
                )

                self.assertFalse(
                    (test_base_dir / "document_chunks.json.tmp").exists()
                )

                print("\nRollback verified successfully.")



    # Test 3: Initial publication failure
    def test_initial_publication_failure_removes_partial_files(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            test_base_dir = Path(temp_dir)

            with patch.object(
                ingestion,
                "BASE_DIR",
                test_base_dir
            ):

                index, chunks = self.create_test_knowledge_base(
                    count=2,
                    version="initial"
                )

                index_path = test_base_dir / "faiss_index.bin"
                chunks_path = test_base_dir / "document_chunks.json"

                self.assertFalse(index_path.exists())
                self.assertFalse(chunks_path.exists())

                original_replace = Path.replace
                failure_observed = []

                def simulated_replace(source, target):

                    if source.name == "document_chunks.json.tmp":

                        failure_observed.append(
                            (
                                index_path.exists(),
                                chunks_path.exists()
                            )
                        )

                        raise PermissionError(
                            "Simulated initial publication failure"
                        )

                    return original_replace(source, target)

                with patch.object(
                    Path,
                    "replace",
                    autospec=True,
                    side_effect=simulated_replace
                ):

                    with self.assertRaisesRegex(
                        RuntimeError,
                        "Knowledge base publication aborted"
                    ):

                        ingestion.save_knowledge_base(
                            index,
                            chunks
                        )

                self.assertEqual(
                    failure_observed,
                    [(True, False)]
                )

                self.assertEqual(
                    list(test_base_dir.iterdir()),
                    []
                )

                print("Initial publication cleanup verified successfully.")


if __name__ == "__main__":

    unittest.main(verbosity=2)
