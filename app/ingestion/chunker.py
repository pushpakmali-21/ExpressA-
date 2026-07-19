from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid

def chunk_documents(documents: list[Document], chunk_size: int = 900, chunk_overlap: int = 150) -> list[Document]:
    """
    Splits documents into smaller chunks suitable for embedding.
    Ensures that the title is prepended to the chunk content to preserve context.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunked_docs = []
    
    for doc in documents:
        # Split the text
        chunks = text_splitter.split_text(doc.page_content)
        
        for i, chunk_text in enumerate(chunks):
            # Prepend title for better semantic retrieval
            title = doc.metadata.get("title", "Unknown Document")
            enhanced_content = f"Title: {title}\n\nContent: {chunk_text}"
            
            # Create a new document for the chunk with enriched metadata
            chunk_metadata = doc.metadata.copy()
            chunk_metadata["chunk_id"] = f"{doc.metadata['source']}_chunk_{i}"
            chunk_metadata["uuid"] = str(uuid.uuid4())
            
            chunk_doc = Document(
                page_content=enhanced_content,
                metadata=chunk_metadata
            )
            chunked_docs.append(chunk_doc)
            
    return chunked_docs
