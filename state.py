from typing import List, TypedDict
from langchain_core.documents import Document

class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: The user input question (may be rewritten on retry).
        sub_queries: A list of sub-queries generated from the original question.
        generation: The LLM generation result.
        documents: A list of documents retrieved from the vector store.
        retry_count: Tracks how many query-rewrite retries have been attempted.
                     Starts at 0; the system allows exactly 1 rewrite before giving up.
    """
    question: str
    sub_queries: List[str]
    generation: str
    documents: List[Document]
    retry_count: int
