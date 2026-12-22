
# Financial Research RAG Assistant

An end-to-end Retrieval-Augmented Generation (RAG) application that enables users to interact with financial annual reports using natural language and receive context-grounded answers with source citations.

The system combines semantic search, keyword retrieval, cross-encoder reranking, and LLM-powered answer generation to simplify financial document analysis.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-red)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-blue)
![Docker](https://img.shields.io/badge/Docker-Containerization-2496ED)
![AWS](https://img.shields.io/badge/AWS-EC2-orange)

## Project Demo

Watch the application demonstration to explore its workflow, user interface, and financial question-answering capabilities.

[![Watch Demo](https://img.shields.io/badge/Watch-Project_Demo-red?style=for-the-badge&logo=youtube)](https://youtu.be/Zq2oOEeR0D8)

## Problem Statement

Financial annual reports often contain hundreds of pages, making manual information extraction time-consuming.

This project simplifies financial research by allowing users to upload PDF documents, ask questions, and receive relevant answers with references to the original source pages.

## Key Features

- Financial PDF upload and document management.
- Automated text extraction, cleaning, and chunking.
- Semantic retrieval using FAISS and Hugging Face embeddings.
- Keyword-based retrieval using BM25.
- Hybrid retrieval and cross-encoder reranking.
- Query normalization and context expansion.
- LLM-powered answer generation using Groq.
- Structured output and citation validation.
- PDF page-level source references.
- Interactive Streamlit frontend and FastAPI backend.
- Lightweight BM25 pipeline for resource-constrained deployment.

## System Architecture

```mermaid
flowchart TD
    A[Financial PDF] --> B[Text Extraction and Cleaning]
    B --> C[Text Chunking and Metadata]
    C --> D[Embedding Generation]
    D --> E[FAISS Vector Store]
    C --> F[BM25 Document Store]

    G[User Question] --> H[Query Normalization]
    H --> I[Semantic Retrieval]
    H --> J[Keyword Retrieval]

    E --> I
    F --> J

    I --> K[Hybrid Retrieval]
    J --> K
    K --> L[Cross-Encoder Reranking]
    L --> M[Context Expansion]
    M --> N[Groq LLM]
    N --> O[Citation Validation]
    O --> P[Answer with Source Pages]
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Backend | FastAPI, Uvicorn |
| RAG Framework | LangChain |
| PDF Processing | PyPDF |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Store | FAISS |
| Keyword Retrieval | BM25 |
| Reranker | BAAI/bge-reranker-base |
| LLM | Qwen via Groq |
| Output Validation | Pydantic |
| Containerization | Docker |
| Cloud Infrastructure | AWS EC2 |
| Version Control | Git, GitHub |

## Document Processing

The primary document used for development and evaluation is the Infosys Integrated Annual Report FY2025–26.

| Parameter | Value |
|---|---:|
| Original PDF Pages | 383 |
| Cleaned Pages | 382 |
| Generated Chunks | 1,629 |
| Chunk Size | 1,000 characters |
| Chunk Overlap | 150 characters |
| Embedding Dimensions | 384 |

## Retrieval Strategy

The advanced RAG pipeline combines multiple retrieval techniques:

1. **Semantic Search:** Retrieves relevant chunks based on semantic similarity using FAISS.
2. **BM25 Search:** Retrieves chunks based on keyword relevance.
3. **Hybrid Retrieval:** Combines semantic and keyword search results.
4. **Reranking:** Uses a cross-encoder to reorder candidate chunks based on relevance.
5. **Context Expansion:** Includes neighboring chunks to preserve additional context.
6. **Answer Generation:** Generates document-grounded answers using the retrieved context.
7. **Citation Validation:** Validates citation IDs and maps them to PDF source pages.

## Project Structure

```text
financial-research-rag/
│
├── app.py
├── src/
│   ├── api.py
│   ├── pdf_loader.py
│   ├── text_cleaner.py
│   ├── chunker_by_langchain.py
│   ├── vector_store.py
│   ├── bm25_store.py
│   ├── reg_pipeline_v2.py
│   ├── reg_pipeline_bm25.py
│   ├── document_registry.py
│   ├── citation_validator.py
│   ├── citation_handler.py
│   └── output_schema.py
│
├── data/
├── requirements.txt
├── requirements-deploy.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Markand3044/financial-research-rag.git
cd financial-research-rag
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
API_URL=http://127.0.0.1:8000
```

### 5. Start the Backend

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

### 6. Start the Frontend

Open another terminal and run:

```bash
streamlit run app.py
```

- Frontend: http://localhost:8501
- API Documentation: http://localhost:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health check |
| POST | `/upload` | Upload and process PDF |
| GET | `/documents` | List uploaded documents |
| GET | `/documents/{document_id}` | Get document details |
| POST | `/ask` | Ask a financial question |
| DELETE | `/documents/{document_id}` | Delete document |

## Example Questions

- What was the company's annual revenue?
- How many employees does the company have?
- What was the operating cash flow?
- How many active clients does the company have?
- What percentage of revenue came from North America?
- What are the company's major business risks?

## Retrieval Evaluation

A golden dataset of 10 financial questions with expected source pages was created to evaluate retrieval performance.

The evaluation compares retrieved PDF pages against expected source pages to identify retrieval failures and improve the pipeline.

| Question | Expected Page | Retrieved Pages | Result |
|---|---:|---|---|
| Revenue in FY2025–26 | 33 | 356, 33, 78, 334, 287 | PASS |
| Number of active clients | 10 | 263, 269, 142, 32, 227 | FAIL |

Further evaluation using Precision@K, Recall@K, MRR, Faithfulness, and Answer Relevancy is planned.

## Deployment

The project follows a separate frontend and backend architecture and explores Docker-based deployment on AWS EC2.

To address limited cloud resources, a lightweight BM25-based pipeline was developed.

| Feature | Advanced Pipeline | Lightweight Pipeline |
|---|---|---|
| Semantic Search | FAISS | Not used |
| Keyword Search | BM25 | BM25 |
| Embedding Model | MiniLM | Not required |
| Reranking | BGE Reranker | Not used |
| LLM | Groq | Groq |
| Memory Requirements | Higher | Lower |

**Deployment Status:** AWS EC2 backend, PDF processing, and BM25 document storage have been verified. Retrieval optimization and public frontend deployment are in progress.

## Challenges and Solutions

| Challenge | Solution |
|---|---|
| Large financial documents | Text chunking and metadata preservation |
| Poor retrieval relevance | Hybrid retrieval and reranking |
| Context loss | Chunk overlap and context expansion |
| LLM hallucinations | Context-grounded prompts and structured outputs |
| Invalid citations | Citation validation and page mapping |
| Limited cloud memory | Lightweight BM25 retrieval and external LLM inference |

## Future Improvements

- Automated RAG evaluation using DeepEval.
- Section-based and hierarchical chunking.
- Query rewriting and multi-query retrieval.
- Financial table-aware retrieval.
- Qdrant or Pinecone integration.
- Multi-document question answering.
- Corrective RAG and Agentic RAG.
- Caching, monitoring, and response latency optimization.
- Complete AWS deployment and CI/CD integration.

## Author

**Markand Vyas**

M.Sc. Applied Mathematics | AI/ML | Data Science | Generative AI

[GitHub Profile](https://github.com/Markand3044)

## Disclaimer

This project is intended for educational and research purposes. Generated financial answers should be verified against the original source documents.

---

If you find this project useful, consider giving it a star.
