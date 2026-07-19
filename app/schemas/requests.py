from pydantic import BaseModel, Field
from typing import Literal

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=5, description="The technical question to ask the RAG assistant.")

class FeedbackRequest(BaseModel):
    question: str = Field(..., min_length=5)
    rating: Literal["up", "down"] = Field(..., description="Must be 'up' or 'down'")
    comment: str | None = None
