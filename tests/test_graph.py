import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document
from app.graph.state import RAGState
from app.graph.nodes import (
    query_analysis_node,
    retriever_node,
    document_grader_node,
    generator_node,
)
from app.graph.edges import check_relevance, check_retry, increment_retry_node


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_doc(content: str = "FastAPI routing content.", source: str = "fastapi.md") -> Document:
    return Document(page_content=content, metadata={"source": source})


def _make_state(**kwargs) -> RAGState:
    """Build a minimal RAGState with sane defaults."""
    defaults = dict(
        question="How do I create a path parameter in FastAPI?",
        rewritten_query="FastAPI path parameter route definition syntax",
        retrieved_docs=[],
        relevant_docs=[],
        generated_answer="",
        sources=[],
        retry_count=0,
    )
    defaults.update(kwargs)
    return RAGState(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Query Analysis Node
# ---------------------------------------------------------------------------

class TestQueryAnalysisNode:

    @patch("app.graph.nodes.get_llm")
    def test_returns_rewritten_query(self, mock_get_llm):
        """Should update 'rewritten_query' in the returned dict."""
        mock_llm = MagicMock()
        mock_llm.return_value = mock_llm  # get_llm() returns mock_llm
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = MagicMock(content="expanded FastAPI path param query")
        # Simulate chain = prompt | llm
        mock_get_llm.return_value.__ror__ = MagicMock(return_value=mock_chain)

        # Patch at module level where chain is built
        with patch("app.graph.nodes.query_rewrite_prompt") as mock_prompt:
            mock_prompt.__or__ = MagicMock(return_value=mock_chain)
            state = _make_state()
            result = query_analysis_node(state)

        assert "rewritten_query" in result
        assert isinstance(result["rewritten_query"], str)

    @patch("app.graph.nodes.get_llm")
    def test_retry_count_passed_to_chain(self, mock_get_llm):
        """The retry_count in state should be forwarded to the chain."""
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = MagicMock(content="broader keyword query")
        with patch("app.graph.nodes.query_rewrite_prompt") as mock_prompt:
            mock_prompt.__or__ = MagicMock(return_value=mock_chain)
            state = _make_state(retry_count=1)
            query_analysis_node(state)

        mock_chain.invoke.assert_called_once()
        call_kwargs = mock_chain.invoke.call_args[0][0]
        assert call_kwargs["retry_count"] == 1


# ---------------------------------------------------------------------------
# Retriever Node
# ---------------------------------------------------------------------------

class TestRetrieverNode:

    @patch("app.graph.nodes.get_vectorstore")
    def test_returns_retrieved_docs(self, mock_get_vs):
        """Should update 'retrieved_docs' with docs returned from vectorstore."""
        docs = [_make_doc(), _make_doc()]
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = docs
        mock_get_vs.return_value.as_retriever.return_value = mock_retriever

        state = _make_state(rewritten_query="path parameter syntax")
        result = retriever_node(state)

        assert "retrieved_docs" in result
        assert len(result["retrieved_docs"]) == 2

    @patch("app.graph.nodes.get_vectorstore")
    def test_uses_rewritten_query(self, mock_get_vs):
        """Retriever should invoke with the rewritten_query from state."""
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        mock_get_vs.return_value.as_retriever.return_value = mock_retriever

        state = _make_state(rewritten_query="my test query")
        retriever_node(state)

        mock_retriever.invoke.assert_called_once_with("my test query")


# ---------------------------------------------------------------------------
# Document Grader Node
# ---------------------------------------------------------------------------

class TestDocumentGraderNode:

    @patch("app.graph.nodes.get_llm")
    def test_relevant_document_is_kept(self, mock_get_llm):
        """Documents where LLM responds 'yes' should be in relevant_docs."""
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = MagicMock(content='{"score": "yes"}')
        with patch("app.graph.nodes.document_grader_prompt") as mock_prompt:
            mock_prompt.__or__ = MagicMock(return_value=mock_chain)
            doc = _make_doc("FastAPI path parameters are defined using curly braces.")
            state = _make_state(retrieved_docs=[doc])
            result = document_grader_node(state)

        assert len(result["relevant_docs"]) == 1

    @patch("app.graph.nodes.get_llm")
    def test_irrelevant_document_is_dropped(self, mock_get_llm):
        """Documents where LLM responds 'no' should not be in relevant_docs."""
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = MagicMock(content='{"score": "no"}')
        with patch("app.graph.nodes.document_grader_prompt") as mock_prompt:
            mock_prompt.__or__ = MagicMock(return_value=mock_chain)
            doc = _make_doc("This document is about cooking recipes.")
            state = _make_state(retrieved_docs=[doc])
            result = document_grader_node(state)

        assert len(result["relevant_docs"]) == 0

    @patch("app.graph.nodes.get_llm")
    def test_mixed_docs_filters_correctly(self, mock_get_llm):
        """Only relevant docs should pass through; irrelevant ones dropped."""
        responses = [
            MagicMock(content='{"score": "yes"}'),
            MagicMock(content='{"score": "no"}'),
            MagicMock(content='{"score": "yes"}'),
        ]
        mock_chain = MagicMock()
        mock_chain.invoke.side_effect = responses
        with patch("app.graph.nodes.document_grader_prompt") as mock_prompt:
            mock_prompt.__or__ = MagicMock(return_value=mock_chain)
            docs = [_make_doc(f"doc {i}") for i in range(3)]
            state = _make_state(retrieved_docs=docs)
            result = document_grader_node(state)

        assert len(result["relevant_docs"]) == 2


# ---------------------------------------------------------------------------
# Generator Node
# ---------------------------------------------------------------------------

class TestGeneratorNode:

    def test_fallback_when_no_relevant_docs(self):
        """Should return fallback answer when relevant_docs is empty."""
        state = _make_state(relevant_docs=[])
        result = generator_node(state)

        assert "cannot answer" in result["generated_answer"].lower()
        assert result["sources"] == []

    @patch("app.graph.nodes.get_llm")
    def test_generates_answer_with_sources(self, mock_get_llm):
        """Should generate answer and extract source metadata."""
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = MagicMock(content="Path parameters use `{param}` syntax.")
        with patch("app.graph.nodes.generator_prompt") as mock_prompt:
            mock_prompt.__or__ = MagicMock(return_value=mock_chain)
            doc = _make_doc(source="fastapi_routing.md")
            state = _make_state(relevant_docs=[doc])
            result = generator_node(state)

        assert result["generated_answer"] == "Path parameters use `{param}` syntax."
        assert "fastapi_routing.md" in result["sources"]

    @patch("app.graph.nodes.get_llm")
    def test_sources_are_deduplicated(self, mock_get_llm):
        """Same source appearing in multiple docs should appear only once."""
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = MagicMock(content="Some answer.")
        with patch("app.graph.nodes.generator_prompt") as mock_prompt:
            mock_prompt.__or__ = MagicMock(return_value=mock_chain)
            docs = [_make_doc(source="fastapi.md") for _ in range(3)]
            state = _make_state(relevant_docs=docs)
            result = generator_node(state)

        assert result["sources"].count("fastapi.md") == 1


# ---------------------------------------------------------------------------
# Edge Functions
# ---------------------------------------------------------------------------

class TestEdgeFunctions:

    def test_check_relevance_routes_to_generate_when_docs_present(self):
        """Should return 'generate' when relevant_docs is non-empty."""
        state = _make_state(relevant_docs=[_make_doc()])
        assert check_relevance(state) == "generate"

    def test_check_relevance_routes_to_check_retry_when_no_docs(self):
        """Should return 'check_retry' when relevant_docs is empty."""
        state = _make_state(relevant_docs=[])
        assert check_relevance(state) == "check_retry"

    def test_check_retry_routes_to_retry_when_under_limit(self):
        """Should return 'retry' when retry_count < MAX_RETRIES."""
        state = _make_state(retry_count=0)
        result = check_retry(state)
        assert result == "retry"

    def test_check_retry_routes_to_generate_when_at_limit(self):
        """Should return 'generate' when retry_count >= MAX_RETRIES."""
        # settings.MAX_RETRIES defaults to 2
        state = _make_state(retry_count=999)
        result = check_retry(state)
        assert result == "generate"

    def test_increment_retry_node_increments_count(self):
        """Should increment retry_count by 1."""
        state = _make_state(retry_count=0)
        result = increment_retry_node(state)
        assert result["retry_count"] == 1

    def test_increment_retry_node_increments_from_nonzero(self):
        """Should correctly increment from any non-zero count."""
        state = _make_state(retry_count=1)
        result = increment_retry_node(state)
        assert result["retry_count"] == 2
