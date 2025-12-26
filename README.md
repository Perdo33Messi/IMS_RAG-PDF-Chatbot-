# 📄 RAG PDF Chatbot  
**A Document Question Answering System based on FastAPI · Inngest · Qdrant · Streamlit**

This project is an **engineering-oriented RAG (Retrieval-Augmented Generation) system** that builds a knowledge base from PDF documents and enables natural language question answering over them.

The system combines **asynchronous workflows** with **synchronous user interaction**, achieving a good balance between scalability, reliability, and user experience.

---

## ✨ Features Overview

### 1️⃣ PDF Ingestion (Asynchronous)
- Upload PDF documents
- Automatic text extraction  
  - Includes OCR fallback for scanned PDFs
- Text chunking
- Embedding generation using OpenAI Embeddings
- Vector storage in Qdrant
- The entire pipeline runs as an **Inngest workflow**, supporting:
  - Step-level execution
  - Retries on failure
  - Visual debugging and observability

### 2️⃣ Document-based Question Answering (RAG)
- Users ask questions in natural language
- Questions are embedded into vector space
- Relevant chunks are retrieved from Qdrant
- Retrieved context is injected into the LLM prompt
- The model generates answers **grounded in the document content**
- Answers are returned together with source references

### 3️⃣ Clean Frontend–Backend Separation
- **FastAPI**: business logic, event emission, Inngest integration
- **Inngest**: asynchronous workflow orchestration
- **Qdrant**: vector database
- **Streamlit**: frontend UI (PDF upload + Q&A)

---

## 🏗️ System Architecture

```text
[ Streamlit UI ]
       |
       |  HTTP
       v
[ FastAPI Backend ]
       |
       |  emit event
       v
[ Inngest Workflow Engine ]
       |
       |  async steps
       v
[ Qdrant Vector DB ]  <-->  [ OpenAI API ]
```


### Architecture Highlights

- **Streamlit does not directly call the Inngest Dev Server**
  - The frontend never interacts with the Inngest Dev Server APIs directly.

- **All events are routed through FastAPI**
  - This design avoids:
    - `asyncio` / event loop conflicts (especially with Streamlit)
    - inconsistencies between SDK-based and raw HTTP-based integrations

- **The Inngest Dev Server is used exclusively for**
  - Workflow execution
  - Debugging and observability
  - Inspecting query run outputs and execution traces




## 📁 Project Structure

```text
.
├── main.py               # FastAPI app + Inngest functions + emit endpoints
├── streamlit_app.py      # Frontend UI (PDF upload + Q&A)
├── data_loader.py        # PDF parsing, OCR, chunking, embeddings
├── vector_db.py          # Qdrant storage and search abstraction
├── custom_types.py       # Pydantic data models
├── uploads/              # Uploaded PDF files
├── qdrant_storage/       # Qdrant data volume
├── .env                  # Environment variables (API keys, config)
└── README.md

```

## 🚀 Quick Start

### 1️⃣ Install Dependencies (example)

```bash
pip install fastapi uvicorn streamlit qdrant-client openai inngest python-dotenv llama-index
```

The project uses uv as the Python runner (uv run ...),
but it also works with a standard virtual environment.

### 2️⃣ Start Qdrant (create once, reuse later)

```bash
docker run -d --name qdrant \
  -p 6333:6333 \
  -v ./qdrant_storage:/qdrant/storage \
  qdrant/qdrant

```

For daily development, simply run:

```bash
docker start qdrant
```

## ▶️ Running the Project (3 Terminals Required)

This project consists of **three long-running services**, which must be started in **three separate terminal windows**.

This is an **intentional architectural choice**, not a limitation.

---

### 🖥️ Terminal 1: Start the FastAPI Backend

```bash
uv run uvicorn main:app
```


**What this does**

- Starts the **FastAPI backend**
- Exposes the following endpoints:
  - `/emit/ingest` – triggers PDF ingestion
  - `/emit/query` – triggers RAG queries
  - `/api/inngest` – endpoint consumed by the Inngest Dev Server
- Acts as the **central business logic layer** of the system

**Default address**
```text
http://127.0.0.1:8000
```

### 🖥️ Terminal 2: Start the Inngest Dev Server (Workflow Engine)
```bash
npx inngest-cli@latest dev \
  -u http://127.0.0.1:8000/api/inngest \
  --no-discovery

```

**What this does**

- Starts the **Inngest local development server**
- Responsible for:
  - Executing workflows such as `rag/ingest_pdf` and `rag/query_pdf_ai`
  - Managing step execution, retries, and failure handling
  - Providing execution logs and a visual debugging UI
- Connects to the FastAPI backend via the `/api/inngest` endpoint

**Inngest Dev UI**

```text
http://127.0.0.1:8288
```

### 🖥️ Terminal 3: Start the Streamlit Frontend

```bash
uv run streamlit run ./streamlit_app.py
```

**What this does**

- Launches the **interactive frontend UI**
- Provides:
  - PDF upload interface
  - Document-based question answering
- Streamlit **never talks to Inngest directly**
- All events are routed through **FastAPI**

**Default UI address**
```text
http://localhost:8501
```

## 🔁 Recommended Startup Order

```text
1. docker start qdrant
2. Terminal 1 → FastAPI
3. Terminal 2 → Inngest Dev Server
4. Terminal 3 → Streamlit

```

## 🔑 Environment Variables (.env example)

```text

OPENAI_API_KEY=sk-...
BACKEND_BASE=http://127.0.0.1:8000
INNGEST_API_BASE=http://127.0.0.1:8288/v1

```

## 🧠 Technology Choices

- **FastAPI** – a high-performance asynchronous backend framework, well-suited for AI services
- **Inngest** – an event-driven workflow orchestration engine with built-in retries and observability
- **Qdrant** – a high-performance vector database optimized for RAG use cases
- **Streamlit** – a rapid UI framework for building interactive AI tools
- **OpenAI API** – used for text embeddings and large language model inference




