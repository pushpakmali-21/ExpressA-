import os
import glob
from langchain_core.documents import Document

def load_documents(docs_dir: str = "./data/raw_docs") -> list[Document]:
    """
    Loads markdown files from the specified directory.
    Returns a list of LangChain Document objects.
    """
    documents = []
    
    # We use a simple glob to find markdown files
    md_files = glob.glob(os.path.join(docs_dir, "**/*.md"), recursive=True)
    
    for file_path in md_files:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            
        # Extract title from filename or first line
        filename = os.path.basename(file_path)
        title = filename.replace(".md", "").replace("_", " ").title()
        
        # We can do basic cleaning here if needed
        # Create a LangChain document
        doc = Document(
            page_content=content,
            metadata={
                "source": filename,
                "title": title
            }
        )
        documents.append(doc)
        
    return documents
