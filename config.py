import os
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

import socket
from urllib.parse import urlparse

LOCAL_MODEL_BASE_URL = "http://127.0.0.1:1234/v1" # http://127.0.0.1:1234/v1 LM Studio-val
MODEL_MODE = "LOCAL"

def check_local_model_available():
    """Check if the local model server is reachable."""
    # Mock mode doesn't need the local server
    if MODEL_MODE == "MOCK":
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

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
CHUNK_SEPARATORS = ["\n\n", "\n", " ", ""]

def get_llm():
    """
    Returns a configured ChatOpenAI instance based on MODEL_MODE.
    """
    # Local Llama.cpp server configuration is the only real model option now
    return ChatOpenAI(
        model="placeholder", # Local server handles model mapping
        openai_api_key="sk-no-key",
        openai_api_base=LOCAL_MODEL_BASE_URL,
        temperature=0,
        request_timeout=120
    )
