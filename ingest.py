import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from config import embeddings, CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_SEPARATORS

# Vector Store Path (absolute path to avoid issues with relative paths in different environments)
ABS_PATH = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_PATH = os.path.join(ABS_PATH, "chroma_db")

def ingest_documents():
    """
    Loads the CSRD PDF from data/ and persists the chunked embeddings to ChromaDB.
    """
    data_dir = os.path.join(os.getcwd(), "data")
    
    # Directly use the CSRD.pdf path
    pdf_path = os.path.join(data_dir, "CSRD.pdf")
    
    if not os.path.exists(pdf_path):
        print(f"Error: PDF not found: {pdf_path}")
        return
    
    pdfs = [pdf_path]

    all_docs = []
    for pdf_path in pdfs:
        print(f"Loading {pdf_path}...")
        loader = PyPDFLoader(pdf_path)
        all_docs.extend(loader.load())

    # Split documents recursively (standard for regulatory text)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=CHUNK_SEPARATORS
    )
    splits = text_splitter.split_documents(all_docs)
    print(f"Created {len(splits)} document splits using RecursiveCharacterTextSplitter.")

    # Ingest into Chroma
    print(f"Ingesting into ChromaDB at {CHROMA_DB_PATH}...")
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH
    )
    print("Ingestion complete.")
    return vectorstore

def get_vectorstore():
    """
    Returns the persisted Chroma vector store.

    Raises:
        FileNotFoundError: If the vector store has not been built yet.
                           Run `python ingest.py` to create it.
    """
    if not os.path.exists(CHROMA_DB_PATH):
        raise FileNotFoundError(
            f"Vector store not found at '{CHROMA_DB_PATH}'.\n"
            "Please run 'python ingest.py' first to build the ChromaDB index."
        )

    return Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings
    )

if __name__ == "__main__":
    ingest_documents()
