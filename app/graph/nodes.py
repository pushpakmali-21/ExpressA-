from typing import Any
import json
from langchain_core.documents import Document
from app.graph.state import RAGState
from app.llm.client import get_llm
from app.llm.prompts import query_rewrite_prompt, document_grader_prompt, generator_prompt
from app.vectorstore.chroma_client import get_vectorstore

def query_analysis_node(state: RAGState) -> dict[str, Any]:
    """Rewrites the query based on the retry count to improve retrieval."""
    print("---NODE: QUERY ANALYSIS---")
    question = state["question"]
    retry_count = state.get("retry_count", 0)
    
    llm = get_llm(temperature=0.7) # Slightly higher temp for creative rewriting
    chain = query_rewrite_prompt | llm
    
    response = chain.invoke({"question": question, "retry_count": retry_count})
    rewritten_query = response.content.strip()
    
    print(f"Original: {question}\nRewritten: {rewritten_query}")
    return {"rewritten_query": rewritten_query}


def retriever_node(state: RAGState) -> dict[str, Any]:
    """Retrieves relevant documents from ChromaDB."""
    print("---NODE: RETRIEVAL---")
    query = state["rewritten_query"]
    
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    
    docs = retriever.invoke(query)
    print(f"Retrieved {len(docs)} documents.")
    return {"retrieved_docs": docs}


def document_grader_node(state: RAGState) -> dict[str, Any]:
    """Filters out irrelevant documents."""
    print("---NODE: DOCUMENT GRADER---")
    question = state["question"]
    docs = state["retrieved_docs"]
    
    # We want strict formatting, so we use JSON mode if supported, or a low temperature LLM
    llm = get_llm(temperature=0.0) 
    
    # We'll use tool calling to force JSON output
    # Since Gemini supports structured output via with_structured_output in newer langchain versions,
    # or we can just ask for raw JSON and parse it. Let's use raw JSON parsing for simplicity.
    
    relevant_docs = []
    
    for doc in docs:
        chain = document_grader_prompt | llm
        response = chain.invoke({"question": question, "context": doc.page_content})
        output = response.content.strip().lower()
        
        # Super simple parser
        if "yes" in output or '"score": "yes"' in output or '"score":"yes"' in output:
            relevant_docs.append(doc)
            print("Document marked as RELEVANT.")
        else:
            print("Document marked as IRRELEVANT.")
            
    return {"relevant_docs": relevant_docs}


def generator_node(state: RAGState) -> dict[str, Any]:
    """Generates the final answer and extracts sources."""
    print("---NODE: GENERATOR---")
    question = state["question"]
    relevant_docs = state.get("relevant_docs", [])
    
    if not relevant_docs:
        print("No relevant docs found. Generating fallback answer.")
        return {
            "generated_answer": "I cannot answer this based on the provided documentation.",
            "sources": []
        }
        
    # Combine content
    context = "\n\n---\n\n".join([doc.page_content for doc in relevant_docs])
    
    llm = get_llm(temperature=0.2)
    chain = generator_prompt | llm
    
    response = chain.invoke({"question": question, "context": context})
    answer = response.content.strip()
    
    # Extract sources
    sources = list(set([doc.metadata.get("source", "Unknown") for doc in relevant_docs]))
    
    print(f"Generated answer with {len(sources)} sources.")
    return {"generated_answer": answer, "sources": sources}
