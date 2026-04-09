import logging
from langgraph.graph import StateGraph, END
from state import GraphState
from nodes import (
    decompose_query,
    retrieve,
    rerank_documents,
    grade_documents,
    generate_answer,
    rewrite_query,
    handle_missing_context,
)

logger = logging.getLogger(__name__)


def decide_to_generate(state: GraphState) -> str:
    """
    Determines the next step after document grading.

    The decision implements a one-shot self-correction (the 'C' in CRAG):
    - If relevant docs were found → generate an answer.
    - If no relevant docs AND this is the first attempt (retry_count == 0)
      → rewrite the query and retry the full retrieval pipeline once.
    - If no relevant docs AND we already retried (retry_count >= 1)
      → give up and handle the missing context gracefully.

    Args:
        state: Current graph state

    Returns:
        Next node to execute
    """
    logger.info("---ASSESSING NEXT STEP---")
    filtered_documents = state["documents"]
    retry_count = state.get("retry_count", 0)

    if not filtered_documents:
        if retry_count == 0:
            logger.info("---DECISION: REWRITE QUERY (first attempt failed, retrying once)---")
            return "rewrite_query"
        else:
            logger.info("---DECISION: HANDLE MISSING CONTEXT (retry also failed, giving up)---")
            return "handle_missing_context"
    else:
        logger.info("---DECISION: GENERATE ANSWER---")
        return "generate_answer"


def create_graph():
    """
    Constructs the LangGraph workflow for Corrective RAG (CRAG).

    The graph implements a self-correcting pipeline:
      decompose_query → retrieve → rerank → grade
                                              ├─ [docs found] → generate → END
                                              ├─ [no docs, retry=0] → rewrite_query → retrieve → rerank → grade
                                              │                              └─ [no docs, retry=1] → handle_missing → END
                                              └─ [no docs, retry≥1] → handle_missing → END
    """
    workflow = StateGraph(GraphState)

    # Define Nodes
    workflow.add_node("decompose_query", decompose_query)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("rerank_documents", rerank_documents)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("handle_missing_context", handle_missing_context)

    # Primary pipeline edges
    workflow.set_entry_point("decompose_query")
    workflow.add_edge("decompose_query", "retrieve")
    workflow.add_edge("retrieve", "rerank_documents")
    workflow.add_edge("rerank_documents", "grade_documents")

    # Conditional edge: generate, rewrite, or give up
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
            "handle_missing_context": "handle_missing_context",
        }
    )

    # Self-correction loop: rewrite feeds back into the retrieval pipeline
    workflow.add_edge("rewrite_query", "retrieve")

    # Terminal edges
    workflow.add_edge("generate_answer", END)
    workflow.add_edge("handle_missing_context", END)

    # Compile
    return workflow.compile()


# Instance for external use
graph = create_graph()
