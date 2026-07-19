from langgraph.graph import StateGraph, END
from app.graph.state import RAGState
from app.graph.nodes import query_analysis_node, retriever_node, document_grader_node, generator_node
from app.graph.edges import check_relevance, check_retry, increment_retry_node

def build_graph():
    """Builds and compiles the LangGraph StateGraph."""
    
    workflow = StateGraph(RAGState)
    
    # 1. Define Nodes
    workflow.add_node("query_analysis", query_analysis_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("document_grader", document_grader_node)
    workflow.add_node("generator", generator_node)
    workflow.add_node("increment_retry", increment_retry_node)
    
    # 2. Define Entry Point
    workflow.set_entry_point("query_analysis")
    
    # 3. Define Main Linear Edges
    workflow.add_edge("query_analysis", "retriever")
    workflow.add_edge("retriever", "document_grader")
    
    # 4. Define Conditional Edges
    workflow.add_conditional_edges(
        "document_grader",
        check_relevance,
        {
            "generate": "generator",
            "check_retry": "increment_retry"
        }
    )
    
    workflow.add_conditional_edges(
        "increment_retry",
        check_retry,
        {
            "retry": "query_analysis",
            "generate": "generator"
        }
    )
    
    # 5. Define End
    workflow.add_edge("generator", END)
    
    # Compile
    app = workflow.compile()
    return app
