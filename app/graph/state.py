from typing import TypedDict, List
from langchain_core.documents import Document

class RAGState(TypedDict):
    """
    Represents the state of our LangGraph execution.
    """
    question: str
    rewritten_query: str
    retrieved_docs: List[Document]
    relevant_docs: List[Document]
    generated_answer: str
    sources: List[str]
    retry_count: int
