# Agentic RAG Chatbot & Analytics Dashboard

An advanced, production-ready **Agentic Retrieval-Augmented Generation (RAG)** engine built with **FastAPI**, **LangChain / OpenAI**, **ChromaDB**, and **Vanilla HTML/JS/CSS**.

## 🌟 Key Features

- **Query Routing**: Automatically classifies queries between Local Document Retrieval, Web Search (Tavily), and Direct Chat.
- **Self-Grading RAG**: Evaluates retrieved document relevance and response faithfulness.
- **Web Search Fallback**: Automatically searches the web when local documents don't provide a complete answer.
- **Interactive Trace Dashboard**: Real-time visualization of agent decision steps, source citations, and analytics metrics.
- **Document Management**: Drag-and-drop support for PDF, TXT, and MD files with vector indexing.

## 🚀 Quickstart

1. **Clone the repository**:
   ```bash
   git clone https://github.com/karthik12-k/agentic-rag-chatbot-.git
   cd agentic-rag-chatbot-
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables**:
   Copy `.env.example` to `.env` and set your API keys:
   ```bash
   cp .env.example .env
   ```
   Add your `OPENAI_API_KEY` to `.env`.

4. **Run the Application**:
   ```bash
   python main.py
   ```

5. **Access the Dashboard**:
   Open your browser and navigate to `http://127.0.0.1:8000/`.
