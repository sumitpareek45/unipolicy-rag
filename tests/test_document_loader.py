"""Tests for the document_loader module.

These tests verify that:
- Documents are correctly loaded from compressed JSONL files
- Metadata is properly preserved on each document
- The 'content' field is preferred over 'text' for page_content
- The max_documents limit is respected
- Empty records are skipped during loading
- Missing files raise FileNotFoundError
"""

import sys
import os
import pytest

# ---------------------------------------------------------------------------
# Path setup: allow imports from the project's src/ directory
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from unipolicy.document_loader import load_documents


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestLoadDocuments:
    """Tests for the load_documents function."""

    def test_load_documents_returns_correct_count(self, sample_dataset_path):
        """Loading sample data should return 4 docs (1 empty record skipped)."""
        docs = load_documents(sample_dataset_path)
        # 5 records total, 1 empty → expect 4 documents
        assert len(docs) == 4

    def test_load_documents_preserves_metadata(self, sample_dataset_path):
        """First loaded document should carry the correct metadata fields."""
        docs = load_documents(sample_dataset_path)
        first = docs[0]

        assert first.metadata["doc_id"] == "test-001"
        assert first.metadata["title"] == "Travel Expense Policy"
        assert first.metadata["url"] == "https://www.uni-kassel.de/test/page1"
        assert first.metadata["language"] == "en"

    def test_load_documents_prefers_content_over_text(self, sample_dataset_path):
        """page_content should come from the 'content' field, not 'text'."""
        docs = load_documents(sample_dataset_path)
        first = docs[0]

        # The 'content' field has the full paragraph; 'text' is shorter.
        expected_start = "Employees must submit travel expense reports"
        assert first.page_content.startswith(expected_start)
        # Make sure it is NOT the shorter 'text' value
        assert first.page_content != (
            "Travel Expense Policy\n\nEmployees must submit "
            "travel expense reports within 30 days."
        )

    def test_load_documents_max_limit(self, sample_dataset_path):
        """Passing max_documents=2 should return at most 2 documents."""
        docs = load_documents(sample_dataset_path, max_documents=2)
        assert len(docs) == 2

    def test_load_documents_skips_empty_records(self, sample_dataset_path):
        """The empty record (test-004) must not appear in the results."""
        docs = load_documents(sample_dataset_path)
        doc_ids = [d.metadata["doc_id"] for d in docs]
        assert "test-004" not in doc_ids

    def test_load_documents_handles_missing_file(self, tmp_path):
        """A nonexistent file path should raise FileNotFoundError."""
        bad_path = str(tmp_path / "nonexistent.jsonl.gz")
        with pytest.raises(FileNotFoundError):
            load_documents(bad_path)
