import os
import sys

# Add the project root to the python path so imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.ingestion.loader import load_documents
from app.ingestion.chunker import chunk_documents
from app.vectorstore.chroma_client import store_documents

def main():
    print("Starting ingestion pipeline...")
    
    # 1. Load documents
    print("Loading documents from data/raw_docs...")
    docs = load_documents("./data/raw_docs")
    print(f"Loaded {len(docs)} documents.")
    
    if not docs:
        print("No documents found. Please add markdown files to data/raw_docs.")
        return

    # 2. Chunk documents
    print("Chunking documents...")
    chunked_docs = chunk_documents(docs)
    print(f"Generated {len(chunked_docs)} chunks.")
    
    # 3. Store in VectorDB
    print("Embedding and storing in ChromaDB... (This may take a minute if downloading the model)")
    store_documents(chunked_docs)
    print("Successfully ingested all documents into ChromaDB!")

if __name__ == "__main__":
    main()
