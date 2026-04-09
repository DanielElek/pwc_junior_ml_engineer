import logging
from langgraph.graph import StateGraph, END
from state import GraphState
from nodes import decompose_query, retrieve, rerank_documents, grade_documents, generate_answer, handle_missing_context

logger = logging.getLogger(__name__)

def decide_to_generate(state: GraphState) -> str:
    """
    Determines whether to generate an answer or handle missing context.
    
    Args:
        state: Current graph state
    
    Returns:
        Next node to execute
    """
    logger.info("---ASSESSING NEXT STEP---")
    filtered_documents = state["documents"]
    
    if not filtered_documents:
        logger.info("---DECISION: HANDLE MISSING CONTEXT---")
        return "handle_missing_context"
    else:
        logger.info("---DECISION: GENERATE ANSWER---")
        return "generate_answer"

def create_graph():
    """
    Constructs the LangGraph workflow for Corrective RAG.
    """
    workflow = StateGraph(GraphState)
    
    # Define Nodes
    workflow.add_node("decompose_query", decompose_query)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("rerank_documents", rerank_documents)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("handle_missing_context", handle_missing_context)
    
    # Built edges
    workflow.set_entry_point("decompose_query")
    workflow.add_edge("decompose_query", "retrieve")
    workflow.add_edge("retrieve", "rerank_documents")
    workflow.add_edge("rerank_documents", "grade_documents")
    
    # Conditional edge
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "handle_missing_context": "handle_missing_context",
            "generate_answer": "generate_answer"
        }
    )
    
    # End node
    workflow.add_edge("generate_answer", END)
    workflow.add_edge("handle_missing_context", END)
    
    # Compile
    return workflow.compile()

# Instance for external use
graph = create_graph()
