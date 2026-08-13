# 🎓 Exam Buddy — Universal All-Subject AI Study Assistant & RAG System

**Exam Buddy** is an advanced, production-ready AI study assistant and document RAG (Retrieval-Augmented Generation) platform powered by **FastAPI**, **ChromaDB**, **Ollama (`qwen2.5-coder:7b` & `nomic-embed-text`)**, **Tesseract OCR**, and **Streamlit**.

Designed as a **universal academic study assistant**, Exam Buddy supports **all subjects and disciplines** — including Biology, Medicine, Computer Science, Physics, Chemistry, Law, History, Literature, Economics, Business, Mathematics, and Engineering.

---

## ✨ Core Features

- 💬 **Context-Aware Study Chat**: Ask questions across your lecture slides (`.pptx`), notes (`.docx`), textbooks (`.pdf`), and images (`.png`, `.jpg`). Responses include slide/page citations and confidence metrics.
- 📝 **AI Practice Quiz Generator**: Instantly generate custom multiple-choice questions (MCQs) with options A/B/C/D, answer keys, comprehensive explanations, and interactive score tracking.
- 📄 **Executive Study Guide Generator**: Synthesize heavy study materials into structured revision guides complete with summaries, key terms & definitions, main takeaways, and essay/discussion prompts.
- ⚡ **Instant Document Deduplication**: Uses SHA-256 fingerprinting to index files. Re-uploading existing files finishes in **~10ms** without redundant OCR or embedding computation.
- 🔍 **Hybrid Retrieval Engine (RRF)**: Merges lexical keyword search (**BM25 Okapi**) with dense semantic vector search (**ChromaDB + Nomic Embed Text**) via Reciprocal Rank Fusion.
- 👁️ **Multi-Language OCR Engine**: Automatically applies OpenCV preprocessing (CLAHE contrast & deskewing) and Tesseract OCR for scanned PDFs and image-based notes.

---

## 📐 System Architecture & End-to-End Workflow

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion & Deduplication"]
        A["User Uploads Document<br/>PDF / PPTX / DOCX / Image"] --> B["Save to Temp Disk & Compute SHA-256 Hash"]
        B --> C{"SHA-256 Hash Exists<br/>in ChromaDB?"}
        C -- Yes --> D["Instant Reuse of Existing Document ID<br/>Skip Re-Processing & OCR"]
        C -- No --> E["File Validation & MIME Check"]
    end

    subgraph Extraction ["2. Multi-Format Text Extraction & OCR"]
        E --> F["Extract Text<br/>pypdf / python-docx / python-pptx"]
        E --> G{"Scanned PDF or Image?"}
        G -- Yes --> H["OpenCV Preprocessing<br/>Deskewing + CLAHE Contrast"]
        H --> I["Tesseract 5.0 OCR Engine"]
        F --> J["Raw Text Blocks"]
        I --> J
    end

    subgraph Normalization ["3. Normalization & Token Chunking"]
        J --> K["Unicode NFC Normalization & Artifact Removal"]
        K --> L["300+ Abbreviation Expansions & Entity Extraction"]
        L --> M["Page-Aware Dynamic Token Chunking<br/>512-token chunks with page ranges"]
    end

    subgraph VectorDB ["4. Embedding & Vector Storage"]
        M --> N["Ollama Embedding Engine<br/>nomic-embed-text 768-dim"]
        N --> O[("ChromaDB Persistent Vector Store<br/>Cosine Similarity + Metadata")]
    end

    subgraph Retrieval ["5. Hybrid Retrieval Engine"]
        P["User Study Query / Prompt"] --> Q["Query Vector Embedder<br/>nomic-embed-text"]
        P --> R["BM25 Okapi Lexical Search"]
        Q --> S["Semantic Vector Search"]
        R --> T["Reciprocal Rank Fusion - RRF<br/>Configurable Alpha 0.0 to 1.0"]
        S --> T
        T --> U["Top-K Relevant Chunks with Citations"]
    end

    subgraph RAG ["6. RAG Engine & Confidence Scorer"]
        U --> V["Prompt Builder<br/>Token Budget Enforcement & Citations"]
        V --> W["Ollama LLM Generation<br/>qwen2.5-coder:7b"]
        W --> X["Multi-Signal Confidence Scorer<br/>Retrieval 40% | LLM 35% | OCR 15% | Entity 10%"]
    end

    subgraph Output ["7. Interactive Study Assistant Tools"]
        X --> Y1["Study Chat<br/>Context Q&A with Slide/Page Citations"]
        X --> Y2["Practice Quiz Generator<br/>MCQs with Options, Answers & Explanations"]
        X --> Y3["Executive Study Guide<br/>Chapter Summaries, Key Terms & Prompts"]
    end
```

---

## 🛠️ Technology Stack

- **Backend API Framework**: FastAPI, Uvicorn, Pydantic v2
- **Frontend Interface**: Streamlit (Dark Theme, Responsive Controls)
- **Vector Database**: ChromaDB (Persistent storage, Cosine distance)
- **LLM & Embeddings**: Ollama (`qwen2.5-coder:7b` & `nomic-embed-text`)
- **Document Extractors**: `pypdf`, `python-docx`, `python-pptx`, `Pillow`
- **OCR & Computer Vision**: Tesseract OCR 5.0, OpenCV (`opencv-python-headless`), `deskew`
- **Lexical Search**: `rank-bm25`
- **Testing & Tooling**: `pytest`, `pytest-asyncio`, `httpx`

---

## ⚡ Quick Start (Windows)

Simply run **`run_app.bat`** or execute in your terminal:

```cmd
run_app.bat
```

This script automatically:
1. Activates the Python virtual environment (`.venv`)
2. Launches the **FastAPI Backend** on `http://localhost:8000` (Swagger docs at `http://localhost:8000/docs`)
3. Launches the **Streamlit Frontend UI** on `http://localhost:8501`

---

## 🔌 API Endpoint Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/ingest` | Upload and ingest documents (PDF, DOCX, PPTX, PNG, JPG) with automatic deduplication. |
| `POST` | `/api/v1/query` | Execute context-aware RAG Q&A query over uploaded materials. |
| `POST` | `/api/v1/study/quiz` | Auto-generate multiple-choice practice quiz questions. |
| `POST` | `/api/v1/study/guide` | Auto-generate executive study guides and chapter revision summaries. |
| `GET` | `/api/v1/query/documents` | List all ingested study documents currently stored in vector database. |
| `DELETE`| `/api/v1/query/documents/{doc_id}`| Delete a document and purge all associated vector chunks. |
| `GET` | `/health` | System health probe, configuration state, and Ollama status check. |

---

## 🧪 Automated Testing

Run the complete test suite using `pytest`:

```bash
.venv\Scripts\activate
pytest tests/ -v
```

All test cases (ingestion, vector store, OCR engine, confidence scoring, text processor, and study engine) run and pass clean!
