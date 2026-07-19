from functools import lru_cache
from pathlib import Path
import traceback

from fastapi import APIRouter, HTTPException, BackgroundTasks, UploadFile, File
from app.schemas.requests import QueryRequest, FeedbackRequest
from app.schemas.responses import QueryResponse, IngestResponse, DocumentsResponse, FeedbackResponse

router = APIRouter()


@lru_cache(maxsize=1)
def get_rag_app():
    """Build and cache the RAG graph only when the query endpoint needs it."""
    from app.graph.builder import build_graph

    return build_graph()

@router.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """Answers a user's technical question using the RAG workflow."""
    try:
        # Initialize state
        initial_state = {
            "question": request.question,
            "retry_count": 0
        }
        
        rag_app = get_rag_app()
        final_state = rag_app.invoke(initial_state, config={"recursion_limit": 10})
        
        return QueryResponse(
            answer=final_state.get("generated_answer", "Error generating answer."),
            sources=final_state.get("sources", []),
            retries_used=final_state.get("retry_count", 0)
        )
    except (ImportError, ModuleNotFoundError) as e:
        print(f"Missing RAG dependency in /query: {traceback.format_exc()}")
        raise HTTPException(
            status_code=503,
            detail=f"RAG dependencies are not installed or configured: {e}",
        )
    except ValueError as e:
        if "GEMINI_API_KEY" in str(e):
            raise HTTPException(status_code=503, detail=str(e))
        raise HTTPException(status_code=500, detail="An internal error occurred during RAG generation.")
    except Exception:
        print(f"Error in /query: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail="An internal error occurred during RAG generation.")


@router.post("/ingest", response_model=IngestResponse)
async def trigger_ingestion(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(default=[]),
):
    """Triggers the ingestion pipeline dynamically.

    Optionally accepts one or more Markdown (.md) files to ingest.
    If no files are provided, re-ingests everything in data/raw_docs/.
    Uploaded files are saved to data/raw_docs/ before the pipeline runs.
    """
    from scripts.run_ingestion import main as run_ingestion

    # Save any uploaded files into the raw_docs directory first
    if files:
        raw_docs_path = Path("data/raw_docs")
        raw_docs_path.mkdir(parents=True, exist_ok=True)

        saved = []
        for upload in files:
            if not upload.filename.endswith(".md"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: '{upload.filename}'. Only .md files are accepted.",
                )
            dest = raw_docs_path / upload.filename
            content = await upload.read()
            dest.write_bytes(content)
            saved.append(upload.filename)

        msg = f"Saved {len(saved)} file(s) ({', '.join(saved)}) and started ingestion in the background."
    else:
        msg = "No files uploaded. Re-ingesting all documents from data/raw_docs/ in the background."

    background_tasks.add_task(run_ingestion)

    return IngestResponse(status="success", message=msg)


@router.get("/documents", response_model=DocumentsResponse)
async def list_documents():
    """Lists unique documents currently stored in ChromaDB."""
    try:
        from app.vectorstore.chroma_client import get_chroma_client

        client = get_chroma_client()
        collection = client.get_collection("tech_docs")
        result = collection.get(include=["metadatas"])
        
        sources = set()
        for meta in result.get("metadatas", []):
            if meta and "source" in meta:
                sources.add(meta["source"])
                
        return DocumentsResponse(documents=sorted(sources))
    except (ImportError, ModuleNotFoundError):
        return DocumentsResponse(documents=[])
    except Exception:
        # Collection might not exist yet.
        return DocumentsResponse(documents=[])


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(request: FeedbackRequest):
    """Accepts user feedback for a generated answer."""
    # In a real app, this would save to a database.
    print(f"Feedback received: {request.rating} for '{request.question}'. Comment: {request.comment}")
    return FeedbackResponse(status="recorded", message="Thank you for your feedback.")
