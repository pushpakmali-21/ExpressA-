from fastapi import FastAPI
import uvicorn
from app.api.routes import router as api_router

app = FastAPI(title="RAG Assistant API")

app.include_router(api_router, prefix="/api/v1")

@app.get("/")
def read_root():
    return {"status": "ok", "message": "RAG Assistant API is running. Go to /docs for Swagger UI."}

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
