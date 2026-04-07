# Corrective RAG (CRAG) Assistant

## Overview
This repository contains a production-ready **Corrective Retrieval-Augmented Generation (CRAG)** application built in Python using **LangGraph**, **LangChain**, and **ChromaDB**. Designed to autonomously analyze domain-specific datasets (such as regulatory ESG texts like the CSRD or financial reports), the system utilizes an "active grader" workflow that evaluates retrieved context *before* answering. This guarantees much higher faithfulness to the source material and minimizes hallucinations compared to naive RAG pipelines.

The application features a modular architecture supporting both a CLI and a web-based interface. It enables real-time progress streaming using Server-Sent Events (SSE) and allows users to seamlessly hot-swap between privacy-first local LLM deployments (via Llama.cpp) and high-performance cloud APIs (via OpenRouter).

## Key Features
- **Agentic LangGraph Workflow**: Implements a robust state machine with conditional routing (Retrieve → Grade Context → Route to Generation or Fallback).
- **Autonomous Context Grading**: Employs an LLM-as-a-judge to evaluate the relevance of individual vector chunks against the user query, actively discarding unhelpful data.
- **Model & Data Flexibility**: Toggle between a lightweight local model deployment and advanced API models instantly via `.env` or the web interface. Serve different datasets dynamically using the `DATA_MODE` feature.
- **Multi-Domain Ingestion**: Automated pipeline that parses unstructured PDF documents, chunks them keeping semantic borders intact, and stores embeddings in a local ChromaDB instance.
- **Real-Time SSE Web UI**: A Flask backend streams the agent's thought process (node execution, chunk grading results, PDF page citations) directly to the frontend, establishing a highly transparent user experience.

## Architecture & Logic Flow
The core Agentic workflow is governed by an internal state manager:
1. **Decompose Query (`decompose_query`)**: The LLM analyzes the user query and breaks it down into 2-3 simpler sub-queries (Subtask Decomposition).
2. **Retrieve (`retrieve`)**: Queries ChromaDB with HuggingFace embeddings (`all-MiniLM-L6-v2`) to pull the top semantically similar chunks for *each* sub-query, forming a comprehensive context pool.
3. **Grade Context (`grade_documents`)**: The LLM individually scores each retrieved chunk for relevance, strictly outputting binary scores to filter the viable context.
4. **Decision Edge**: 
   - If *any* relevant documents remain, the graph routes to **Answer Generation**.
   - If *no* relevant documents are approved by the grader, it safely routes to a **Missing Context Handler** to inform the user instead of guessing.
5. **Generate Answer (`generate_answer`)**: The LLM synthesizes a clear, concise answer sourced *exclusively* from the approved context chunks.

*For more details, see [`architecture.md`](./architecture.md) and [`evaluation.md`](./evaluation.md).*

## File Structure & Component Map

### Core Pipeline Architecture
- `graph.py`: The LangGraph orchestrator. Constructs the state graph machine, defining nodes and constructing the conditional edges that power the agentic decision loops.
- `nodes.py`: The execution engines for the graph steps (`decompose_query`, `retrieve`, `grade_documents`, `generate_answer`, `handle_missing_context`). Includes the exact LLM prompt designs and manages the emission of UI web events.
- `state.py`: Defines the `GraphState` shared typed-dict structure (tracking `question`, `sub_queries`, `documents`, and `generation`) that passes through nodes during a query lifecycle.
- `config.py`: Application configurator. Parses `.env` settings to initialize the specific LangChain Chat Models based on `MODEL_MODE` (e.g., API config with custom headers vs Local server mapped routes) and declares chunking parameters.

### Data & Backend
- `ingest.py`: PDF ingestion and vector store initialization. Utilizes `PyPDFLoader` to extract raw text from `/data/` and slices it using `RecursiveCharacterTextSplitter`. Persists the resulting context mapping to `Chroma`.
- `server.py`: The Flask backend web server. Exposes REST endpoints to switch system states dynamically and maintains the SSE (Server-Sent Events) event stream for the application's frontend. 
- `main.py`: An interactive, terminal-based CLI for testing and interacting with the CRAG workflow without launching the web server.

### Docs
- `architecture.md`: In-depth developer documentation explaining the conceptual background, prompt strategies, and design rationale behind the CRAG system.
- `evaluation.md`: Outlines current systemic limitations and proposes an advanced RAGAS-based automated evaluation framework for tracking generation faithfulness metrics.

## Getting Started

### Prerequisites
- Python 3.9+
- A configured `.env` file containing your variables (e.g., `OPENROUTER_KEY`, `MODEL_MODE=API`, `DATA_MODE=CSRD`).

### Installation
1. Clone the repository and navigate to the project directory.
2. Install necessary dependencies from the requirements file:
   ```bash
   pip install -r requirements.txt
   ```
3. Load your domain-specific PDF into the `/data/` folder and ensure the name matches your `DATA_MODE` variable (e.g., `data/CSRD.pdf`).

### Usage

**Web Interface (Recommended)**
```bash
python server.py
```
Open `http://localhost:5000` in your web browser. The graph application will automatically provision the vector store database on the very first execution.

**Terminal CLI Mode**
```bash
python main.py
```
Launch an interactive terminal query session showcasing raw step-by-step agentic log outputs.

---
*Developed for the PwC Junior ML Engineer Assessment.*
