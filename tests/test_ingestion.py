
import unittest
import tempfile

from pathlib import Path
from unittest.mock import patch
from pypdf import PdfWriter

from app import ingestion


class TestDocumentIngestion(unittest.TestCase):

    # Test 1: Reject an empty TXT document
    def test_empty_txt_aborts_ingestion(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            test_data_dir = Path(temp_dir)

            valid_file = test_data_dir / "valid_policy.txt"

            valid_file.write_text(
                "Employees receive 20 days of annual leave.",
                encoding="utf-8"
            )

            empty_file = test_data_dir / "empty_policy.txt"

            empty_file.write_text(
                "",
                encoding="utf-8"
            )

            with patch.object(
                ingestion,
                "DATA_DIR",
                test_data_dir
            ):

                with self.assertRaisesRegex(
                    RuntimeError,
                    "empty_policy.txt"
                ):

                    ingestion.load_all_documents()


    # Test 2: Reject a corrupted PDF document
    def test_corrupted_pdf_aborts_ingestion(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            test_data_dir = Path(temp_dir)

            valid_file = test_data_dir / "valid_policy.txt"

            valid_file.write_text(
                "Employees must follow company policies.",
                encoding="utf-8"
            )

            corrupted_file = (
                test_data_dir / "corrupted_policy.pdf"
            )

            corrupted_file.write_bytes(
                b"This is not a valid PDF document."
            )

            with patch.object(
                ingestion,
                "DATA_DIR",
                test_data_dir
            ):

                with self.assertRaisesRegex(
                    RuntimeError,
                    "corrupted_policy.pdf"
                ):

                    ingestion.load_all_documents()


    # Test 3: Reject a PDF page without text
    def test_blank_pdf_page_rejected(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            blank_file = (
                Path(temp_dir) / "blank_policy.pdf"
            )

            writer = PdfWriter()

            writer.add_blank_page(
                width=612,
                height=792
            )

            with open(blank_file, "wb") as file:

                writer.write(file)

            with self.assertRaisesRegex(
                ValueError,
                "No extractable text on page 1"
            ):

                ingestion.load_pdf_document(blank_file)


    # Test 4: Blank PDF must abort combined ingestion
    def test_blank_pdf_aborts_ingestion(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            test_data_dir = Path(temp_dir)

            valid_file = test_data_dir / "valid_policy.txt"

            valid_file.write_text(
                "Employees must follow company policies.",
                encoding="utf-8"
            )

            blank_file = (
                test_data_dir / "blank_policy.pdf"
            )

            writer = PdfWriter()

            writer.add_blank_page(
                width=612,
                height=792
            )

            with open(blank_file, "wb") as file:

                writer.write(file)

            with patch.object(
                ingestion,
                "DATA_DIR",
                test_data_dir
            ):

                with self.assertRaisesRegex(
                    RuntimeError,
                    "blank_policy.pdf"
                ):

                    ingestion.load_all_documents()


if __name__ == "__main__":

    unittest.main(verbosity=2)
