"""
Graph nodes for the Corrective RAG pipeline.
Accepts an optional `emit` callback for real-time progress streaming.
"""
from typing import List, Literal, Optional, Callable
import json
from sentence_transformers import CrossEncoder
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from state import GraphState
from config import get_llm
from ingest import get_vectorstore

# Global progress callback — set per-request by the server
_emit: Optional[Callable] = None

def set_emit(fn: Optional[Callable]):
    """Register a progress callback for the current request."""
    global _emit
    _emit = fn

def emit(event: str, data: dict):
    """Fire a progress event if a callback is registered."""
    if _emit:
        _emit(event, data)


# ──────────────────────────────────────────────
# Pydantic model for structured relevance grading
# ──────────────────────────────────────────────
class GradeRelevance(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: Literal["yes", "no"] = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )


def decompose_query(state: GraphState):
    """Decomposes a complex query into simpler sub-queries."""
    print("---DECOMPOSING QUERY---")
    question = state["question"]
    
    emit("decompose_start", {"message": "Analyzing question for sub-tasks…"})
    
    llm = get_llm()
    system_prompt = (
        "You are a query decomposition expert. Your task is to break down complex queries into 2-3 simpler, more focused sub-queries. "
        "If the question is extremely simple, you may return just one query. "
        "Return ONLY a JSON array of strings, e.g., [\"sub-query 1\", \"sub-query 2\"]. Do not include markdown formatting or any other text."
    )
    
    user_prompt = f"Decompose this question: {question}"
    
    try:
        res = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])
        
        # Clean potential markdown output just in case
        raw_output = res.content.strip()
        if raw_output.startswith("```json"):
            raw_output = raw_output[7:-3].strip()
        elif raw_output.startswith("```"):
            raw_output = raw_output[3:-3].strip()
            
        sub_queries = json.loads(raw_output)
        if not isinstance(sub_queries, list):
            sub_queries = [question]
    except Exception as e:
        print(f"---ERROR DECOMPOSING QUERY: {str(e)}---")
        emit("error", {"message": f"API Error during query decomposition: {str(e)}"})
        sub_queries = [question] # Fallback to original question

    print(f"---SUB-QUERIES GENERATED: {sub_queries}---")
    emit("decompose_done", {
        "message": f"Created {len(sub_queries)} sub-queries for broader search.",
        "sub_queries": sub_queries
    })
    
    return {"sub_queries": sub_queries, "question": question}


def retrieve(state: GraphState):
    """Retrieves documents from the vectorstore using all sub-queries."""
    print("---RETRIEVING---")
    emit("retrieve_start", {"message": "Searching the document for relevant passages…"})

    question = state["question"]
    sub_queries = state.get("sub_queries", [question])
    vectorstore = get_vectorstore()
    
    all_documents = []
    seen_contents = set()
    
    for i, sq in enumerate(sub_queries):
        emit("retrieve_subquery", {"message": f"Retrieving context for sub-query {i+1}: '{sq}'…"})
        # Reduce k to 5 per sub-query to keep total context size manageable
        docs = vectorstore.similarity_search(sq, k=5)
        for d in docs:
            if d.page_content not in seen_contents:
                seen_contents.add(d.page_content)
                all_documents.append(d)

    emit("retrieve_done", {
        "message": f"Found {len(all_documents)} unique candidate passages across {len(sub_queries)} sub-queries",
        "count": len(all_documents),
    })

    # Log document details for inspection
    for i, doc in enumerate(all_documents):
        content = doc.page_content
        char_count = len(content)
        start_preview = content[:150].replace("\n", "\\n")
        end_preview = content[-150:].replace("\n", "\\n")
        print(f"\n--- [Document {i+1} Retrieval Details] ---")
        print(f"Total Character Count: {char_count}")
        print(f"First 150 chars: {start_preview}")
        print(f"Last 150 chars:  {end_preview}")
        print("-" * 40)

    return {"documents": all_documents, "question": question}


def rerank_documents(state: GraphState):
    """
    Re-ranks retrieved documents using a local Cross-Encoder model.
    Filters the results down to the top 5 most relevant documents.
    """
    print("---RERANKING DOCUMENTS---")
    emit("rerank_start", {"message": "Re-ranking retrieved passages with Cross-Encoder…"})

    question = state["question"]
    documents = state["documents"]
    
    if not documents:
        print("---NO DOCUMENTS TO RERANK---")
        return {"documents": [], "question": question}

    print(f"---DOCUMENTS BEFORE RE-RANKING: {len(documents)}---")

    # Initialize the local Cross-Encoder model
    # Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (balanced speed/accuracy)
    model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)

    # Prepare pairs for the Cross-Encoder: (question, document_content)
    # The Cross-Encoder predicts a relevance score for each pair.
    sentence_pairs = [[question, doc.page_content] for doc in documents]
    
    # Compute scores (higher is more relevant)
    scores = model.predict(sentence_pairs)

    # Attach scores to documents for sorting
    for i, doc in enumerate(documents):
        doc.metadata["relevance_score"] = float(scores[i])

    # Sort documents by score in descending order
    documents.sort(key=lambda x: x.metadata["relevance_score"], reverse=True)

    # Keep ONLY the top 5 documents
    reranked_documents = documents[:5]

    print(f"---DOCUMENTS AFTER RE-RANKING: {len(reranked_documents)}---")
    
    # Log top scores for visibility
    for i, doc in enumerate(reranked_documents):
        print(f"Top {i+1} Score: {doc.metadata['relevance_score']:.4f}")

    emit("rerank_done", {
        "message": f"Successfully re-ranked and filtered to top {len(reranked_documents)} most relevant passages.",
        "count": len(reranked_documents),
    })

    return {"documents": reranked_documents, "question": question}


def grade_documents(state: GraphState):
    """Determines whether the retrieved documents are relevant to the question."""
    print("---CHECKING DOCUMENT RELEVANCE TO QUESTION---")
    question = state["question"]
    documents = state["documents"]

    emit("grade_start", {
        "message": f"Grading {len(documents)} passages for relevance…",
        "total": len(documents),
    })

    llm = get_llm()
    
    system_prompt = (
        "You are a grader assessing relevance of a retrieved document to a user question.\n"
        "Return ONLY the word 'yes' if the document is relevant, or 'no' if it is not.\n"
        "Do not include any other text or explanation."
    )

    filtered_documents = []

    for i, d in enumerate(documents):
        page = d.metadata.get("page", "?")
        emit("grade_chunk", {
            "message": f"Checking passage {i + 1} of {len(documents)} (PDF page {page + 1 if isinstance(page, int) else page})…",
            "index": i,
            "total": len(documents),
            "page": page,
        })

        user_prompt = f"User question: {question} \n\n Retrieved document: {d.page_content}"
        
        try:
            # Using direct invocation for maximum compatibility with all API models
            res = llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])
            
            raw_grade = res.content.strip().lower()
            print(f"---GRADE RAW OUTPUT [{i+1}]: {raw_grade}---")
            
            # Robust parsing for 'yes' or 'no'
            relevant = "yes" in raw_grade
            
        except Exception as e:
            print(f"---ERROR GRADING DOCUMENT {i+1}: {str(e)}---")
            emit("error", {"message": f"API Error during grading: {str(e)}"})
            relevant = False # Fallback to not relevant on error

        if relevant:
            print(f"---GRADE [{i+1}]: RELEVANT---")
            filtered_documents.append(d)
        else:
            print(f"---GRADE [{i+1}]: NOT RELEVANT---")

        emit("grade_result", {
            "index": i,
            "page": page,
            "relevant": relevant,
            "message": (
                f"Passage {i + 1} (page {page + 1 if isinstance(page, int) else page}): {'✓ relevant' if relevant else '✗ not relevant'}"
            ),
        })

    emit("grade_done", {
        "message": f"{len(filtered_documents)} of {len(documents)} passages passed",
        "kept": len(filtered_documents),
        "total": len(documents),
    })

    return {"documents": filtered_documents, "question": question}


def generate_answer(state: GraphState):
    """Generates answer using RAG."""
    print("---GENERATING FINAL ANSWER---")
    emit("generate_start", {"message": "Synthesising answer from relevant passages…"})

    question = state["question"]
    documents = state["documents"]
    llm = get_llm()

    context = "\n\n".join([d.page_content for d in documents])
    prompt = f"""You are an assistant for question-answering tasks. 
    Use the following pieces of retrieved context to answer the question. 
    If you don't know the answer, just say that you don't know. 
    Use three sentences maximum and keep the answer concise.
    
    Question: {question} 
    
    Context: {context} 
    
    Answer:"""

    try:
        generation = llm.invoke([HumanMessage(content=prompt)])
        print(f"---GENERATION COMPLETE---")
        emit("generate_done", {"message": "Answer ready"})
        return {"generation": generation.content, "documents": documents, "question": question}
    except Exception as e:
        print(f"---ERROR GENERATING ANSWER: {str(e)}---")
        emit("error", {"message": f"API Error during generation: {str(e)}"})
        return {"generation": f"Sorry, I encountered an error while generating the answer: {str(e)}", "documents": documents, "question": question}


def handle_missing_context(state: GraphState):
    """Handles cases where no relevant documents are found."""
    print("---HANDLING MISSING CONTEXT---")
    emit("no_context", {"message": "No relevant passages found in the document."})
    return {"generation": "I cannot answer this question based on the retrieved ESG/IFRS documents."}
