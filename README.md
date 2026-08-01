# 🤖 Agentic RAG Chatbot & Analytics Dashboard

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-Latest-1C3C3C.svg)](https://www.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-VectorDB-orange.svg)](https://www.trychroma.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An advanced, production-grade **Agentic Retrieval-Augmented Generation (RAG)** engine and interactive analytics dashboard built with **FastAPI**, **LangChain / OpenAI**, **ChromaDB**, and **Vanilla HTML/JS/CSS**.

Unlike naïve RAG systems that blindly query a vector store, this system features **autonomous query routing**, **self-grading document relevance (Corrective RAG)**, **automatic web search fallback**, and **real-time execution trace visualization** with self-evaluation metrics (Faithfulness & Answer Relevance).

---

## 📸 Overview & Features

### Key Highlights

- 🔀 **Intent-Based Query Routing**: Automatically analyzes user prompts and routes them to one of three pathways:
  - `VEC_DB`: Searches local vector store for document-specific questions.
  - `WEB_SEARCH`: Queries real-time web search for current news, general knowledge, or coding solutions.
  - `DIRECT_CHAT`: Handles general greetings and conversational prompts directly without retrieval overhead.
- 📄 **Vector Knowledge Ingestion**: Drag-and-drop support for **PDF**, **TXT**, and **MD** documents. Text is automatically chunked (`RecursiveCharacterTextSplitter`, chunk size 1000, overlap 200) and embedded into persistent **ChromaDB** using OpenAI `text-embedding-3-small`.
- ⚖️ **Self-Grading & Corrective RAG (CRAG)**: Evaluates retrieved document chunks for true query relevance before passing them to the generator. If all chunks are graded irrelevant or if the database is empty, it automatically triggers a **Web Search Fallback**.
- 🌐 **Dual Web Search Engines**: Uses **Tavily Search API** for accurate, structured web retrieval, with zero-config fallback to **DuckDuckGo Search** if no Tavily API key is provided.
- 📊 **Real-Time Trace Visualizer & Self-Evaluation**:
  - Live trace panel shows each step taken by the agent (Routing → Retrieval → Grading → Fallback → Generation → Evaluation).
  - Displays source citations for local documents or web URLs.
  - Evaluates generated responses in real-time for **Faithfulness** (0.0 – 1.0) and **Answer Relevance** (0.0 – 1.0).
- ⚙️ **Flexible Configuration**: Securely input OpenAI and Tavily API keys directly via the UI dashboard (stored in local browser storage) or configure them via server-side `.env` variables.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    User([User Prompt]) --> Router{1. Intent Router}

    Router -->|General Chat| DirectChat[Direct LLM Response]
    Router -->|Web/Code/Current Info| WebSearch[2a. Web Search<br/>Tavily / DuckDuckGo]
    Router -->|Local Documents| ChromaDB[(2b. Chroma Vector DB)]

    ChromaDB -->|Retrieve Chunks| Grader{3. Relevancy Grader}
    Grader -->|Relevant Chunks Found| Generator[4. Answer Generator]
    Grader -->|Irrelevant / Empty DB| WebSearch Fallback

    WebSearch Fallback --> WebSearch
    WebSearch --> Generator

    DirectChat --> Evaluator[5. Self-Evaluator]
    Generator --> Evaluator

    Evaluator --> UI[Interactive Dashboard<br/>Response + Traces + Metrics + Sources]
```

---

## 📁 Project Structure

```text
agentic-rag-chatbot/
│
├── main.py              # FastAPI application server, endpoints, & static mounting
├── agent.py             # Agentic RAG logic (VectorStore, Router, Grader, Evaluator)
├── config.py            # Pydantic environment configuration & directory manager
├── requirements.txt     # Python dependencies
├── .env.example         # Template for environment variables
├── README.md            # Comprehensive project documentation
│
├── data/                # Directory for uploaded raw files (.pdf, .txt, .md)
├── chroma_db/           # Persistent ChromaDB vector database files
│
└── static/              # Frontend Web Dashboard
    ├── index.html       # Single-page UI layout & settings modal
    ├── style.css        # Custom dark-theme styling, glassmorphic UI, animations
    └── app.js           # Client-side API interactions, file upload, trace rendering
```

---

## 🚀 Quickstart Guide

### Prerequisites

- **Python 3.9+** installed on your system.
- An **OpenAI API Key** (Required for embeddings and LLM reasoning).
- *(Optional)* A **Tavily API Key** for optimized web search fallback.

---

### 1. Clone the Repository

```bash
git clone https://github.com/karthik12-k/agentic-rag-chatbot-.git
cd agentic-rag-chatbot-
```

### 2. Set Up Virtual Environment & Install Dependencies

**On Linux/macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

### 3. Environment Configuration

Copy the example environment file:
```bash
cp .env.example .env
```

Open `.env` in a text editor and insert your credentials:
```env
# OpenAI API Key (Required)
OPENAI_API_KEY=sk-proj-your_openai_api_key_here

# Tavily API Key (Optional for web search fallback)
TAVILY_API_KEY=tvly-your_tavily_api_key_here
```

> **Note**: You can also skip setting API keys in `.env` and enter them directly into the **System Configuration** panel on the web interface.

---

### 4. Run the Application

Start the FastAPI server using Uvicorn:

```bash
python main.py
```

Or using Uvicorn directly:
```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

---

### 5. Access the Web Dashboard

Open your browser and navigate to:
👉 **`http://127.0.0.1:8000/`**

---

## 🔌 API Reference

### 1. Chat Endpoint
**`POST /api/chat`**

Executes the complete Agentic RAG workflow.

- **Headers** *(Optional override)*:
  - `x-openai-api-key`: Custom OpenAI API Key
  - `x-tavily-api-key`: Custom Tavily API Key
- **Request Body**:
  ```json
  {
    "query": "What are the key findings in the uploaded quarterly report?"
  }
  ```
- **Response**:
  ```json
  {
    "answer": "The quarterly report highlights a 25% revenue growth...",
    "route": "VEC_DB",
    "sources": ["quarterly_report.pdf"],
    "source_type": "Local Database",
    "traces": [
      {
        "step": "Router",
        "status": "Routed to: VEC_DB",
        "detail": "Query asks about local documentation."
      },
      ...
    ],
    "metrics": {
      "faithfulness": 1.0,
      "relevance": 0.95,
      "reasoning": "Response directly answers query based strictly on context."
    }
  }
  ```

---

### 2. File Upload & Ingestion
**`POST /api/upload`**

Uploads a document file, chunks it, and indexes it into the local Chroma vector store.

- **Headers**:
  - `x-openai-api-key`: Required if `OPENAI_API_KEY` is not set in `.env`.
- **Form Data**:
  - `file`: File upload (`.pdf`, `.txt`, or `.md`)
- **Response**:
  ```json
  {
    "filename": "sample_doc.pdf",
    "message": "Ingested 14 chunks from sample_doc.pdf successfully."
  }
  ```

---

### 3. System Status
**`GET /api/status`**

Returns health status, API key status, and list of indexed files.

- **Response**:
  ```json
  {
    "api_configured": true,
    "indexed_files": ["sample_doc.pdf"],
    "directories": {
      "data_dir": "D:\\chatbot\\data",
      "db_dir": "D:\\chatbot\\chroma_db"
    }
  }
  ```

---

## ⚙️ Advanced Configuration (`config.py`)

You can customize models and vector store parameters in `config.py` or `.env`:

| Setting | Default Value | Description |
| :--- | :--- | :--- |
| `LLM_MODEL` | `gpt-4o-mini` | OpenAI LLM model used for routing, generation, and grading. |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model used for vector store indexing. |
| `CHROMA_COLLECTION_NAME` | `agentic_rag_collection` | Name of the collection stored inside ChromaDB. |
| `DATA_DIR` | `./data` | Directory where raw uploaded files are preserved. |
| `DB_DIR` | `./chroma_db` | Storage location for persistent ChromaDB files. |

---

## 🧪 How to Use the Dashboard

1. **Configure API Key**: Enter your OpenAI API key in the left-hand **System Configuration** panel and click **Save & Connect**.
2. **Ingest Documents**: Drag and drop a PDF, TXT, or MD file into the **Knowledge Ingestion** zone. Watch the document get chunked and indexed into ChromaDB.
3. **Ask Questions**:
   - Ask about your document: *"Summarize section 2 of the uploaded document."*
   - Ask general queries: *"Hello, how can you help me today?"*
   - Ask real-time/web queries: *"What are the latest developments in AI technology?"*
4. **Inspect Traces & Metrics**: Expand the **Agent Traces & Citations** panel under any response to view exact routing reasoning, relevancy checks, source citations, and Faithfulness/Relevance metrics.

---

## 🛠️ Tech Stack

- **Backend Framework**: [FastAPI](https://fastapi.tiangolo.com/)
- **Agent Orchestration**: [LangChain](https://www.langchain.com/)
- **LLM & Embeddings**: [OpenAI GPT-4o-mini & text-embedding-3-small](https://platform.openai.com/)
- **Vector Storage**: [ChromaDB](https://www.trychroma.com/)
- **Search Engines**: [Tavily Search API](https://tavily.com/) & [DuckDuckGo Search](https://duckduckgo.com/)
- **Document Extractors**: PyPDF & TextLoader
- **Frontend**: Vanilla JavaScript (ES6+), CSS3 (Custom Dark Theme with Glassmorphism), FontAwesome Icons

---

## 🤝 Contributing

Contributions are welcome! If you'd like to improve the routing logic, add new document loaders, or enhance the dashboard UI:

1. Fork the project repository.
2. Create your feature branch (`git checkout -b feature/AmazingFeature`).
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
