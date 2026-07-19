from pydantic import BaseModel
from typing import List

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    retries_used: int

class IngestResponse(BaseModel):
    status: str
    message: str

class DocumentsResponse(BaseModel):
    documents: List[str]

class FeedbackResponse(BaseModel):
    status: str
    message: str
