import pytest
import os
import tempfile
from langchain_core.documents import Document
from app.ingestion.loader import load_documents
from app.ingestion.chunker import chunk_documents


class TestLoader:
    """Tests for the document loading functionality."""

    def test_load_markdown_files(self, tmp_path):
        """Should load all .md files from a directory."""
        # Create a temp markdown file
        md_file = tmp_path / "test_doc.md"
        md_file.write_text("# Test Document\n\nThis is a test document about FastAPI routing.", encoding="utf-8")

        docs = load_documents(str(tmp_path))

        assert len(docs) == 1
        assert isinstance(docs[0], Document)
        assert "FastAPI routing" in docs[0].page_content

    def test_loader_returns_correct_metadata(self, tmp_path):
        """Each loaded document should have 'source' and 'title' metadata."""
        md_file = tmp_path / "fastapi_routing.md"
        md_file.write_text("# Routing\n\nSome content.", encoding="utf-8")

        docs = load_documents(str(tmp_path))

        assert docs[0].metadata["source"] == "fastapi_routing.md"
        assert docs[0].metadata["title"] == "Fastapi Routing"

    def test_loader_ignores_non_md_files(self, tmp_path):
        """Should only load .md files, not .txt or others."""
        (tmp_path / "readme.txt").write_text("A text file.", encoding="utf-8")
        (tmp_path / "notes.md").write_text("# Notes\n\nSome notes.", encoding="utf-8")

        docs = load_documents(str(tmp_path))

        assert len(docs) == 1
        assert docs[0].metadata["source"] == "notes.md"

    def test_loader_returns_empty_for_empty_directory(self, tmp_path):
        """Should return empty list for directory with no .md files."""
        docs = load_documents(str(tmp_path))
        assert docs == []

    def test_loader_handles_recursive_subdirectories(self, tmp_path):
        """Should recursively find .md files in subdirectories."""
        sub_dir = tmp_path / "sub"
        sub_dir.mkdir()
        (sub_dir / "nested.md").write_text("# Nested\n\nNested content.", encoding="utf-8")

        docs = load_documents(str(tmp_path))

        assert len(docs) == 1
        assert docs[0].metadata["source"] == "nested.md"


class TestChunker:
    """Tests for the document chunking functionality."""

    def _make_doc(self, content: str, source: str = "test.md", title: str = "Test") -> Document:
        return Document(page_content=content, metadata={"source": source, "title": title})

    def test_long_document_is_chunked(self):
        """A document longer than chunk_size should be split into multiple chunks."""
        long_content = "This is a sentence about FastAPI routing. " * 50  # ~2100 chars
        doc = self._make_doc(long_content)

        chunks = chunk_documents([doc], chunk_size=900, chunk_overlap=150)

        assert len(chunks) > 1

    def test_short_document_produces_single_chunk(self):
        """A document shorter than chunk_size should produce exactly one chunk."""
        short_content = "FastAPI is a modern web framework."
        doc = self._make_doc(short_content)

        chunks = chunk_documents([doc], chunk_size=900, chunk_overlap=150)

        assert len(chunks) == 1

    def test_chunks_have_title_prepended(self):
        """Each chunk's content should start with 'Title: ...'."""
        doc = self._make_doc("Some content here.", title="FastAPI Routing")

        chunks = chunk_documents([doc])

        assert chunks[0].page_content.startswith("Title: FastAPI Routing")

    def test_chunks_have_required_metadata(self):
        """Each chunk should have 'source', 'chunk_id', and 'uuid' in metadata."""
        doc = self._make_doc("Some content here.", source="fastapi.md", title="FastAPI")

        chunks = chunk_documents([doc])

        meta = chunks[0].metadata
        assert "source" in meta
        assert "chunk_id" in meta
        assert "uuid" in meta

    def test_chunk_id_format(self):
        """chunk_id should follow '{source}_chunk_{index}' format."""
        doc = self._make_doc("Some content.", source="routing.md")

        chunks = chunk_documents([doc])

        assert chunks[0].metadata["chunk_id"] == "routing.md_chunk_0"

    def test_chunk_ids_are_sequential(self):
        """Multiple chunks from same document should have sequential IDs."""
        long_content = "Word content about FastAPI. " * 100
        doc = self._make_doc(long_content, source="api.md")

        chunks = chunk_documents([doc], chunk_size=300, chunk_overlap=50)

        for i, chunk in enumerate(chunks):
            assert chunk.metadata["chunk_id"] == f"api.md_chunk_{i}"

    def test_each_chunk_has_unique_uuid(self):
        """Every chunk should have a unique UUID."""
        long_content = "Content about routing and dependencies. " * 100
        doc = self._make_doc(long_content)

        chunks = chunk_documents([doc], chunk_size=300, chunk_overlap=50)
        uuids = [c.metadata["uuid"] for c in chunks]

        assert len(uuids) == len(set(uuids)), "UUIDs must be unique across all chunks"
