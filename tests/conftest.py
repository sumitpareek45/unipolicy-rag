"""Shared test fixtures for UniPolicy tests."""

import pytest
import gzip
import json
import os
import tempfile

from langchain_core.documents import Document


@pytest.fixture
def sample_records():
    """Sample JSONL records mimicking the university dataset."""
    return [
        {
            "doc_id": "test-001",
            "url": "https://www.uni-kassel.de/test/page1",
            "language": "en",
            "title": "Travel Expense Policy",
            "content": "Employees must submit travel expense reports within 30 days of returning from a business trip. Reports should be filed through the SAP ESS system. Required documents include receipts for all expenses over 10 EUR.",
            "text": "Travel Expense Policy\n\nEmployees must submit travel expense reports within 30 days.",
        },
        {
            "doc_id": "test-002",
            "url": "https://www.uni-kassel.de/test/page2",
            "language": "en",
            "title": "Research Funding Guidelines",
            "content": "Research funding applications must be submitted through the central research office. The application deadline for internal grants is March 15th each year. Principal investigators must hold a permanent position at the university.",
            "text": "Research Funding Guidelines\n\nResearch funding applications must be submitted through the central research office.",
        },
        {
            "doc_id": "test-003",
            "url": "https://www.uni-kassel.de/test/page3",
            "language": "en",
            "title": "IT Services Help Desk",
            "content": "The IT help desk is available Monday through Friday from 8:00 to 17:00. Students and staff can reach the help desk by email at it-support@uni-kassel.de or by phone at +49 561 804-5555. Common issues include VPN setup, email configuration, and software licensing.",
            "text": "IT Services Help Desk\n\nThe IT help desk is available Monday through Friday.",
        },
        {
            "doc_id": "test-004",
            "url": "https://www.uni-kassel.de/test/page4",
            "language": "en",
            "title": "",
            "content": "",
            "text": "",
        },  # Empty record - should be skipped
        {
            "doc_id": "test-005",
            "url": "https://www.uni-kassel.de/test/page5",
            "language": "de",
            "title": "Procurement Guidelines",
            "content": "All purchases exceeding 500 EUR require approval from the department head. Orders above 5,000 EUR must go through the central procurement office. Vendors must be selected from the approved supplier list when available.",
            "text": "Procurement Guidelines\n\nAll purchases exceeding 500 EUR require approval.",
        },
    ]


@pytest.fixture
def sample_dataset_path(sample_records, tmp_path):
    """Create a temporary compressed JSONL dataset file."""
    dataset_file = tmp_path / "documents.jsonl.gz"
    with gzip.open(str(dataset_file), "wt", encoding="utf-8") as f:
        for record in sample_records:
            f.write(json.dumps(record) + "\n")
    return str(dataset_file)


@pytest.fixture
def sample_documents():
    """Pre-built LangChain Document objects for testing."""
    return [
        Document(
            page_content="Employees must submit travel expense reports within 30 days of returning from a business trip. Reports should be filed through the SAP ESS system. Required documents include receipts for all expenses over 10 EUR.",
            metadata={
                "doc_id": "test-001",
                "title": "Travel Expense Policy",
                "url": "https://www.uni-kassel.de/test/page1",
                "language": "en",
            },
        ),
        Document(
            page_content="Research funding applications must be submitted through the central research office. The application deadline for internal grants is March 15th each year. Principal investigators must hold a permanent position at the university.",
            metadata={
                "doc_id": "test-002",
                "title": "Research Funding Guidelines",
                "url": "https://www.uni-kassel.de/test/page2",
                "language": "en",
            },
        ),
        Document(
            page_content="The IT help desk is available Monday through Friday from 8:00 to 17:00. Students and staff can reach the help desk by email at it-support@uni-kassel.de or by phone at +49 561 804-5555. Common issues include VPN setup, email configuration, and software licensing.",
            metadata={
                "doc_id": "test-003",
                "title": "IT Services Help Desk",
                "url": "https://www.uni-kassel.de/test/page3",
                "language": "en",
            },
        ),
        Document(
            page_content="All purchases exceeding 500 EUR require approval from the department head. Orders above 5,000 EUR must go through the central procurement office. Vendors must be selected from the approved supplier list when available.",
            metadata={
                "doc_id": "test-005",
                "title": "Procurement Guidelines",
                "url": "https://www.uni-kassel.de/test/page5",
                "language": "de",
            },
        ),
    ]


@pytest.fixture
def sample_chunks(sample_documents):
    """Document chunks with chunk_index metadata."""
    chunks = []
    for doc in sample_documents:
        chunk = Document(
            page_content=doc.page_content,
            metadata={**doc.metadata, "chunk_index": 0},
        )
        chunks.append(chunk)
    return chunks
