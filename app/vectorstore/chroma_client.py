import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_community.vectorstores import Chroma
from app.vectorstore.embeddings import get_embedding_model
from app.config import settings

def get_chroma_client() -> chromadb.PersistentClient:
    """Returns the raw ChromaDB persistent client."""
    client = chromadb.PersistentClient(
        path=settings.VECTOR_DB_PATH,
        settings=ChromaSettings(anonymized_telemetry=False)
    )
    return client

def get_vectorstore() -> Chroma:
    """
    Returns the LangChain wrapper for ChromaDB.
    Creates the 'tech_docs' collection if it doesn't exist.
    """
    embedding_model = get_embedding_model()
    
    vectorstore = Chroma(
        collection_name="tech_docs",
        embedding_function=embedding_model,
        persist_directory=settings.VECTOR_DB_PATH
    )
    
    return vectorstore

def store_documents(documents: list):
    """
    Helper function to store chunked documents into ChromaDB.
    """
    vectorstore = get_vectorstore()
    vectorstore.add_documents(documents)
    # Chroma handles persistence automatically when persist_directory is set
    return True
