"""
Graph nodes for the Corrective RAG pipeline.
Accepts an optional `emit` callback for real-time progress streaming.
"""
from typing import List, Literal, Optional, Callable
import json
import logging
import threading
from sentence_transformers import CrossEncoder
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from state import GraphState
from config import get_llm
from ingest import get_vectorstore

logger = logging.getLogger(__name__)

# Thread-local storage for the progress callback.
# Using threading.local() instead of a plain global ensures that concurrent
# Flask requests each have their own independent callback and cannot
# cross-contaminate each other's SSE streams.
_thread_local = threading.local()

def set_emit(fn: Optional[Callable]):
    """Register a progress callback for the current request (thread-safe)."""
    _thread_local.emit_fn = fn

def emit(event: str, data: dict):
    """Fire a progress event if a callback is registered on this thread."""
    fn = getattr(_thread_local, 'emit_fn', None)
    if fn:
        fn(event, data)


# ──────────────────────────────────────────────
# Pydantic model for structured relevance grading
# ──────────────────────────────────────────────
class GradeRelevance(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: Literal["yes", "no"] = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )


def decompose_query(state: GraphState) -> dict:
    """Decomposes a complex query into simpler sub-queries."""
    logger.info("---DECOMPOSING QUERY---")
    question = state["question"]
    
    emit("decompose_start", {"message": "Splitting question into sub-tasks…"})
    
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
        logger.error(f"---ERROR DECOMPOSING QUERY: {str(e)}---")
        emit("error", {"message": f"AI model error during query decomposition: {str(e)}"})
        sub_queries = [question] # Fallback to original question

    logger.info(f"---SUB-QUERIES GENERATED: {sub_queries}---")
    emit("decompose_done", {
        "message": f"Created {len(sub_queries)} sub-queries for broader search.",
        "sub_queries": sub_queries
    })
    
    return {"sub_queries": sub_queries, "question": question}


def retrieve(state: GraphState) -> dict:
    """Retrieves documents from the vectorstore using all sub-queries."""
    logger.info("---RETRIEVING---")
    emit("retrieve_start", {"message": "Searching the document for relevant parts…"})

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
        "message": f"Found {len(all_documents)} unique candidate parts across {len(sub_queries)} sub-queries",
        "count": len(all_documents),
    })

    # Log document details for inspection
    for i, doc in enumerate(all_documents):
        content = doc.page_content
        char_count = len(content)
        start_preview = content[:150].replace("\n", "\\n")
        end_preview = content[-150:].replace("\n", "\\n")
        logger.debug(f"\n--- [Document {i+1} Retrieval Details] ---")
        logger.debug(f"Total Character Count: {char_count}")
        logger.debug(f"First 150 chars: {start_preview}")
        logger.debug(f"Last 150 chars:  {end_preview}")
        logger.debug("-" * 40)

    return {"documents": all_documents, "question": question}


# Global model cache to avoid re-loading
_cross_encoder = None

def get_cross_encoder():
    """Returns the CrossEncoder model, loading it if necessary."""
    global _cross_encoder
    if _cross_encoder is None:
        # Silencing logs during model loading
        import logging
        logging.getLogger("transformers").setLevel(logging.ERROR)
        logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
        _cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)
    return _cross_encoder

def rerank_documents(state: GraphState) -> dict:
    """
    Re-ranks retrieved documents using a local Cross-Encoder model.
    Filters the results down to the top 5 most relevant documents.
    """
    logger.info("---RERANKING DOCUMENTS---")
    emit("rerank_start", {"message": "Re-ranking retrieved parts with Cross-Encoder…"})

    question = state["question"]
    documents = state["documents"]
    
    if not documents:
        logger.info("---NO DOCUMENTS TO RERANK---")
        return {"documents": [], "question": question}

    logger.info(f"---DOCUMENTS BEFORE RE-RANKING: {len(documents)}---")

    # Initialize the local Cross-Encoder model
    # Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (balanced speed/accuracy)
    model = get_cross_encoder()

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

    logger.info(f"---DOCUMENTS AFTER RE-RANKING: {len(reranked_documents)}---")
    
    # Log top scores for visibility
    for i, doc in enumerate(reranked_documents):
        logger.debug(f"Top {i+1} Score: {doc.metadata['relevance_score']:.4f}")

    emit("rerank_done", {
        "message": f"Successfully re-ranked and filtered to top {len(reranked_documents)} most relevant parts.",
        "count": len(reranked_documents),
    })

    return {"documents": reranked_documents, "question": question}


def grade_documents(state: GraphState) -> dict:
    """Determines whether the retrieved documents are relevant to the question."""
    logger.info("---CHECKING DOCUMENT RELEVANCE TO QUESTION---")
    question = state["question"]
    documents = state["documents"]

    emit("grade_start", {
        "message": f"Checking {len(documents)} parts for relevance…",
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
            "message": f"Checking part {i + 1} of {len(documents)} (PDF page {page + 1 if isinstance(page, int) else page})…",
            "index": i,
            "total": len(documents),
            "page": page,
        })

        user_prompt = f"User question: {question} \n\n Retrieved document: {d.page_content}"
        
        try:
            # Using direct invocation for maximum compatibility with different models
            res = llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])
            
            raw_grade = res.content.strip().lower()
            logger.debug(f"---GRADE RAW OUTPUT [{i+1}]: {raw_grade}---")
            
            # Robust parsing for 'yes' or 'no'
            relevant = "yes" in raw_grade
            
        except Exception as e:
            logger.error(f"---ERROR GRADING DOCUMENT {i+1}: {str(e)}---")
            emit("error", {"message": f"AI model error during checking: {str(e)}"})
            relevant = False # Fallback to not relevant on error

        if relevant:
            logger.debug(f"---GRADE [{i+1}]: RELEVANT---")
            filtered_documents.append(d)
        else:
            logger.debug(f"---GRADE [{i+1}]: NOT RELEVANT---")

        emit("grade_result", {
            "index": i,
            "page": page,
            "relevant": relevant,
            "message": (
                f"Part {i + 1} (page {page + 1 if isinstance(page, int) else page}): {'✓ relevant' if relevant else '✗ not relevant'}"
            ),
        })

    emit("grade_done", {
        "message": f"{len(filtered_documents)} of {len(documents)} parts passed",
        "kept": len(filtered_documents),
        "total": len(documents),
    })

    return {"documents": filtered_documents, "question": question}


import re

def _get_focused_snippets(answer: str, documents: list) -> list:
    """
    Identifies the most relevant sentences in each document relative to the answer.
    Returns documents with pruned page_content.
    """
    focused_docs = []
    # Normalize answer for matching
    answer_words = set(re.findall(r'\w+', answer.lower()))
    
    for doc in documents:
        content = doc.page_content
        # Improved sentence splitter that handles common abbreviations
        # It looks for punctuation followed by space and capital letter, 
        # but uses a negative lookbehind to avoid common abbreviations like i.e., e.g., etc.
        sentences = re.split(r'(?<!i\.e)(?<!e\.g)(?<!etc)(?<!\beg)(?<!\bie)(?<=[.!?])\s+(?=[A-Z0-9\"\'\(])', content)
        
        # If splitting failed or was too aggressive, fallback to basic split
        if len(sentences) <= 1:
            sentences = re.split(r'(?<=[.!?])\s+', content)
        
        scored_sentences = []
        for s in sentences:
            if len(s.strip()) < 15: continue
            s_words = set(re.findall(r'\w+', s.lower()))
            # Score based on word overlap with answer
            overlap = len(s_words.intersection(answer_words))
            scored_sentences.append((overlap, s))
        
        # Sort by score and take top 2-3 sentences
        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        top_sentences = [s for score, s in scored_sentences[:3] if score > 3] # Min threshold
        
        # Fallback to first few sentences if no overlap found
        if not top_sentences:
            top_sentences = sentences[:1]
            
        # Reconstruct focused content
        doc.page_content = " ".join(top_sentences).strip()
        focused_docs.append(doc)
        
    return focused_docs


def generate_answer(state: GraphState) -> dict:
    """Generates answer using RAG."""
    logger.info("---GENERATING FINAL ANSWER---")
    emit("generate_start", {"message": "Synthesising answer from relevant parts…"})

    question = state["question"]
    documents = state["documents"]
    llm = get_llm()

    context = "\n\n".join([d.page_content for d in documents])
    prompt = f"""You are an assistant for question-answering tasks. 
    Use the following pieces of retrieved context to answer the question. 
    If you don't know the answer, just say that you don't know.
    Try to keep the answer concise, unless the question requires a detailed explanation.
    
    Question: {question} 
    
    Context: {context} 
    
    Answer:"""

    try:
        generation = llm.invoke([HumanMessage(content=prompt)])
        answer = generation.content
        logger.info(f"---GENERATION COMPLETE---")
        
        # FOCUS SNIPPETS: Prune document content to only the relevant parts used in the answer
        focused_documents = _get_focused_snippets(answer, documents)
        
        emit("generate_done", {"message": "Answer ready"})
        return {"generation": answer, "documents": focused_documents, "question": question}
    except Exception as e:
        logger.error(f"---ERROR GENERATING ANSWER: {str(e)}---")
        emit("error", {"message": f"AI model error during generation: {str(e)}"})
        return {"generation": f"Sorry, I encountered an error while generating the answer: {str(e)}", "documents": documents, "question": question}


def rewrite_query(state: GraphState) -> dict:
    """
    Rewrites the original question to improve retrieval on a second attempt.
    This node is the core of the 'Corrective' in CRAG: instead of giving up
    when no relevant documents are found, the system rephrases the query once
    and retries the full retrieval → rerank → grade pipeline.
    """
    logger.info("---REWRITING QUERY FOR RETRY---")
    question = state["question"]

    emit("rewrite_start", {
        "message": "No relevant parts found — rewriting query for a second attempt…",
        "original_query": question,
    })

    llm = get_llm()
    system_prompt = (
        "You are a query rewriting expert. A search query failed to retrieve relevant documents. "
        "Rephrase the query to be more specific and better suited to match text in a dense regulatory document. "
        "Return ONLY the rewritten question, with no explanation or extra text."
    )
    user_prompt = f"Rewrite this query to improve document retrieval:\n{question}"

    try:
        res = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])
        rewritten = res.content.strip()
        if not rewritten:
            rewritten = question
    except Exception as e:
        logger.error(f"---ERROR REWRITING QUERY: {str(e)}---")
        rewritten = question

    logger.info(f"---REWRITTEN QUERY: {rewritten}---")
    emit("rewrite_done", {
        "message": f"Query rewritten. Retrying search…",
        "rewritten_query": rewritten,
    })

    return {
        "question": rewritten,
        "sub_queries": [rewritten],  # Single, focused query on retry
        "documents": [],
        "retry_count": state.get("retry_count", 0) + 1,
    }


def handle_missing_context(state: GraphState) -> dict:
    """Handles cases where no relevant documents are found after all retries."""
    logger.info("---HANDLING MISSING CONTEXT---")
    emit("no_context", {"message": "No relevant parts found in the document."})
    return {"generation": "I cannot answer this question with high confidence, try rephrasing the question!"}
