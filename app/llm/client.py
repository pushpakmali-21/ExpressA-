from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import settings
import os

# Ensure the key is exposed to the environment for langchain
os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY

def get_llm(temperature: float = 0.0, model: str = "gemini-2.5-flash") -> ChatGoogleGenerativeAI:
    """
    Returns an instance of the Gemini LLM.
    Temperature is kept low by default to prevent hallucination in RAG.
    """
    if not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set in the environment variables.")
        
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        max_output_tokens=2048,
    )
