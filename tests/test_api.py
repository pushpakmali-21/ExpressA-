import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.api import routes

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "message": "RAG Assistant API is running. Go to /docs for Swagger UI."}

def test_query_validation():
    # Test that a short question is rejected by Pydantic
    response = client.post("/api/v1/query", json={"question": "hi"})
    assert response.status_code == 422 # Unprocessable Entity
    
def test_documents_endpoint():
    response = client.get("/api/v1/documents")
    assert response.status_code == 200
    assert "documents" in response.json()
    assert isinstance(response.json()["documents"], list)

def test_feedback_endpoint():
    response = client.post("/api/v1/feedback", json={
        "question": "What is routing?",
        "rating": "up",
        "comment": "Good answer"
    })
    assert response.status_code == 200
    assert response.json()["status"] == "recorded"

def test_feedback_rating_validation():
    response = client.post("/api/v1/feedback", json={
        "question": "What is routing?",
        "rating": "sideways"
    })
    assert response.status_code == 422

def test_query_reports_missing_rag_dependencies(monkeypatch):
    routes.get_rag_app.cache_clear()

    def raise_missing_dependency():
        raise ModuleNotFoundError("No module named 'langgraph'")

    monkeypatch.setattr(routes, "get_rag_app", raise_missing_dependency)
    response = client.post("/api/v1/query", json={
        "question": "How does routing work?"
    })
    assert response.status_code == 503
