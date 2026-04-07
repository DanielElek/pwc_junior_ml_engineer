from typing import Annotated, List, TypedDict
from langchain_core.documents import Document

class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: The user input question.
        sub_queries: A list of sub-queries generated from the original question.
        generation: The LLM generation result.
        documents: A list of documents retrieved from the vector store.
    """
    question: str
    sub_queries: List[str]
    generation: str
    documents: List[Document]
