import os
import glob
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from config import embeddings, CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_SEPARATORS

# Load environment variables
load_dotenv()

# Vector Store Path
CHROMA_DB_PATH = "./chroma_db"

def ingest_documents():
    """
    Loads PDFs from data/ based on DATA_MODE and persists them to ChromaDB.
    """
    data_mode = os.getenv("DATA_MODE", "CSRD")
    data_dir = os.path.join(os.getcwd(), "data")
    
    # Locate PDFs for the current mode (e.g. data/CSRD.pdf or data/CSRD/*.pdf)
    # The user mentioned data/CSRD.pdf specifically.
    pdf_pattern = os.path.join(data_dir, f"{data_mode}.pdf")
    pdfs = glob.glob(pdf_pattern)
    
    # If not found as a direct file, try searching in a subfolder
    if not pdfs:
        pdf_pattern = os.path.join(data_dir, data_mode, "*.pdf")
        pdfs = glob.glob(pdf_pattern)
        
    if not pdfs:
        print(f"Error: No PDFs found for DATA_MODE={data_mode} in {data_dir}")
        return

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
    """
    if not os.path.exists(CHROMA_DB_PATH):
        return ingest_documents()
    
    return Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings
    )

if __name__ == "__main__":
    ingest_documents()
