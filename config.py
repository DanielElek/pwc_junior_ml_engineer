import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment variables
load_dotenv()

import socket
from urllib.parse import urlparse

LOCAL_MODEL_BASE_URL = os.getenv("LOCAL_MODEL_URL", "http://100.120.90.16:8080/v1")

def check_local_model_available():
    """Check if the local model server is reachable."""
    mode = os.getenv("MODEL_MODE", "LOCAL")
    if mode != "LOCAL":
        return True
        
    parsed = urlparse(LOCAL_MODEL_BASE_URL)
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    
    try:
        with socket.create_connection((host, port), timeout=2.0):
            return True
    except Exception:
        return False


# Embedding config
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# RAG Chunking configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
CHUNK_SEPARATORS = ["\n\n", "\n", " ", ""]

def get_llm():
    """
    Returns a configured ChatOpenAI instance based on MODEL_MODE.
    """
    mode = os.getenv("MODEL_MODE", "LOCAL")
    
    if mode == "API":
        return ChatOpenAI(
            model="google/gemma-4-31b-it",
            openai_api_key=os.getenv("OPENROUTER_KEY"),
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0,
            request_timeout=30,
            # Extra headers for OpenRouter
            default_headers={
                "HTTP-Referer": "https://pwc.agentic-rag.com", # Optional
                "X-Title": "Corrective RAG Application"
            }
        )
    else:
        # Local Llama.cpp server configuration
        return ChatOpenAI(
            model="placeholder", # Local server handles model mapping
            openai_api_key="sk-no-key",
            openai_api_base=LOCAL_MODEL_BASE_URL,
            temperature=0,
            request_timeout=120
        )
