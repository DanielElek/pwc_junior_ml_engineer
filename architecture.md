# Corrective RAG (CRAG) Architecture Report

This document details the architecture of an Agentic Retrieval-Augmented Generation (RAG) system built with **LangGraph** and **Python**.

## 1. Overview: Why CRAG?

Standard RAG pipelines can suffer from "hallucinations" when the retriever returns irrelevant documents. **Corrective RAG (CRAG)** addresses this by adding an "active grader" node that evaluates the retrieved context before generation. If the context is poor, the system autonomously performs a self-correction step (e.g., query rewriting) rather than generating an answer based on noisy data.

## 2. The LangGraph State Machine

The workflow is implemented as a directed graph where each node represents a specific function and transitions are governed by conditional logic.

### 2.1 State Object (`GraphState`)
The state is a shared `TypedDict` that tracks:
- `question`: The original user query.
- `sub_queries`: A list of simpler sub-queries generated from the original question to expand retrieval.
- `generation`: The generated text.
- `documents`: The list of retrieved context chunks.

### 2.2 Nodes
1. **`decompose_query`**: Analyzes the user's question and breaks it down into 2-3 simpler sub-queries (Subtask Decomposition).
2. **`retrieve`**: Uses ChromaDB and HuggingFace embeddings (`all-MiniLM-L6-v2`) to find similar document chunks for *all* generated sub-queries, deduplicating the results.
3. **`grade_documents`**: Uses the configured LLM (Local or API) to perform a binary relevance check on each chunk. This uses Pydantic structured output for reliable machine-to-machine communication.
4. **`generate_answer`**: Computes the final response based strictly on the relevance-filtered context.
5. **`handle_missing_context`**: Safely informs the user if no relevant documents passed the grader, rather than guessing.

### 2.3 Edges & Routing
- `decompose_query` → `retrieve`: Linear transition.
- `retrieve` → `grade_documents`: Linear transition.
- `grade_documents` → `decide_to_generate` (Conditional):
    - If **Relevant Docs > 0**: Route to `generate_answer`.
    - If **Relevant Docs == 0**: Route to `handle_missing_context`.

## 3. Model & Data Toggling Strategy

The system is designed for flexibility, using a `.env` file to control behavior without code changes:
- **`MODEL_MODE`**: Switches the `ChatOpenAI` adapter between a **local Llama.cpp** server (Low latency, data privacy) and a **Minimax** endpoint via OpenRouter (High performance, cloud-based).
- **`DATA_MODE`**: Controls which document subset is loaded into the vector database (e.g., CSRD vs. IFRS), allowing the application to serve multiple domains from a single codebase.

## 4. Design Aesthetics & Visuals

The implementation uses a terminal-based CLI that streams node progress, providing the user with real-time feedback on the agent's "thinking" process (e.g., showing when a query is being rewritten or when documents are being graded).
