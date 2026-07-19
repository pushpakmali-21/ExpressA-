from langchain_community.embeddings import HuggingFaceEmbeddings
from app.config import settings

def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Initializes and returns the sentence-transformer embedding model.
    Downloads the model to a local cache on first run.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},  # Defaulting to cpu for broad compatibility
        encode_kwargs={'normalize_embeddings': True} # Cosine similarity optimization
    )
    return embeddings
