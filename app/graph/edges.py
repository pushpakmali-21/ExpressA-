from app.config import settings
from app.graph.state import RAGState

def check_relevance(state: RAGState) -> str:
    """
    Decides whether to generate the answer or retry retrieval based on relevance.
    """
    relevant_docs = state.get("relevant_docs", [])
    
    if len(relevant_docs) > 0:
        print("---ROUTING: Relevant docs found. Routing to GENERATOR.---")
        return "generate"
    else:
        print("---ROUTING: No relevant docs found. Routing to RETRY CHECK.---")
        return "check_retry"

def check_retry(state: RAGState) -> str:
    """
    Decides whether to retry query analysis or give up and generate fallback.
    """
    retry_count = state.get("retry_count", 0)
    
    if retry_count < settings.MAX_RETRIES:
        print(f"---ROUTING: Retrying ({retry_count + 1}/{settings.MAX_RETRIES}). Routing to QUERY ANALYSIS.---")
        return "retry"
    else:
        print("---ROUTING: Max retries reached. Routing to GENERATOR for fallback.---")
        return "generate"

# A small node that literally just increments the retry count
def increment_retry_node(state: RAGState) -> dict:
    retry_count = state.get("retry_count", 0)
    return {"retry_count": retry_count + 1}
