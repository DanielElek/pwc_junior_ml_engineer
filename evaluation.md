# RAG Evaluation & Bottleneck Analysis

This report identifies current constraints in the CRAG pipeline and proposes a data-driven evaluation strategy for production.

## 1. Identified Bottlenecks

### 1.1 Chunking Strategy
- **Issue**: Standard `RecursiveCharacterTextSplitter` may split semantic units (e.g., table cells across multiple chunks).
- **Impact**: Reduced retrieval accuracy and incomplete context for the LLM.
- **Proposed Fix**: Semantic Chunking or Table-Aware Parsing (e.g., using `Unstructured` or `LlamaParse`).

### 1.2 Embedding Model Limitations
- **Issue**: `all-MiniLM-L6-v2` is a lightweight model focused on speed, not deep semantic understanding.
- **Impact**: Suboptimal similarity search for complex domain-specific queries (Corporate Sustainability Reporting).
- **Proposed Fix**: Update to `BAAI/bge-large-en-v1.5` or `text-embedding-3-small`.

### 1.3 Latency & Local Model Scaling
- **Issue**: Local Llama.cpp servers might experience high TTFT (Time To First Token) during intensive grading loops.
- **Impact**: Slower response times for users.
- **Proposed Fix**: Use KV Caching and potentially batch processing for document grading.

## 2. Proposed Evaluation Framework (RAGAS)

To measure the RAG system's performance, we propose implementing the **RAGAS** (RAG Assessment) framework using three primary metrics:

### 2.1 Faithfulness
- **Definition**: How well the answer matches the retrieved context (No hallucinations).
- **Measurement**: LLM-as-a-judge extracts claims from the answer and verifies them against the context.

### 2.2 Answer Relevance
- **Definition**: How directly the answer addresses the user query.
- **Measurement**: Cosine similarity between the query and generated responses across multiple test runs.

### 2.3 Context Precision & Recall
- **Definition**: The quality of the retrieval phase.
- **Measurement**: Comparing the retrieved chunks against a "ground truth" set of manually annotated relevant chunks for a specific query set.

## 3. Implementation Roadmap
1. Develop a "Gold Standard" dataset of 50 query/context/answer triplets.
2. Integrate a RAGAS evaluation script to run after each major code update.
3. Establish a baseline performance score and set "Pass/Fail" thresholds for CI/CD ingestion.
