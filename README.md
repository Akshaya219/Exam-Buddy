# 🎓 Exam Buddy — Universal All-Subject AI Study Assistant & RAG System

**Exam Buddy** is an advanced, all-subject AI study partner and document RAG (Retrieval-Augmented Generation) system built with **FastAPI**, **ChromaDB**, **Ollama (`qwen2.5-coder:7b` & `nomic-embed-text`)**, **Tesseract OCR**, and **Streamlit**.

Designed as a **universal academic study assistant**, Exam Buddy supports **all subjects and disciplines** — including Biology, Medicine, Physics, Chemistry, Law, History, Literature, Economics, Business, Mathematics, and Engineering.

---

## 📐 System Architecture & End-to-End Workflow

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion & Deduplication"]
        A[User Uploads Document\nPDF / PPTX / DOCX / Image] --> B[Save to Temp Disk & Compute SHA-256 Hash]
        B --> C{SHA-256 Hash Exists\nin ChromaDB?}
        C -- Yes --> D[Instant Reuse of Existing Document ID\nSkip Re-Processing & OCR]
        C -- No --> E[File Validation & MIME Check]
    end

    subgraph Extraction ["2. Multi-Format Text Extraction & OCR"]
        E --> F[Extract Text\npypdf / python-docx / python-pptx]
        E --> G[Scanned PDF or Image?]
        G -- Yes --> H[OpenCV Preprocessing\nDeskewing + CLAHE Contrast]
        H --> I[Tesseract 5.0 OCR Engine]
        F --> J[Raw Text Blocks]
        I --> J
    end

    subgraph Normalization ["3. Normalization & Token Chunking"]
        J --> K[Unicode NFC Normalization & Artifact Removal]
        K --> L[300+ Abbreviation Expansions & Entity Extraction]
        L --> M[Page-Aware Dynamic Token Chunking\n512-token chunks with page ranges]
    end

    subgraph VectorDB ["4. Embedding & Vector Storage"]
        M --> N[Ollama Embedding Engine\nnomic-embed-text: 768-dim]
        N --> O[(ChromaDB Persistent Vector Store\nCosine Similarity + Metadata)]
    end

    subgraph Retrieval ["5. Hybrid Retrieval Engine"]
        P[User Study Query / Prompt] --> Q[Query Vector Embedder\nnomic-embed-text]
        P --> R[BM25 Okapi Lexical Search]
        Q --> S[Semantic Vector Search]
        R --> T[Reciprocal Rank Fusion - RRF\nConfigurable Alpha 0.0 - 1.0]
        S --> T
        T --> U[Top-K Relevant Chunks with Citations]
    end

    subgraph RAG ["6. RAG Engine & Confidence Scorer"]
        U --> V[Prompt Builder\nToken Budget Enforcement & Citations]
        V --> W[Ollama LLM Generation\nqwen2.5-coder:7b]
        W --> X[Multi-Signal Confidence Scorer\nRetrieval 40% | LLM 35% | OCR 15% | Entity 10%]
    end

    subgraph Output ["7. Interactive Study Assistant Tools"]
        X --> Y1[💬 Study Chat\nContext Q&A with Slide/Page Citations]
        X --> Y2[📝 Practice Quiz Generator\nMCQs with Options, Answers & Explanations]
        X --> Y3[🎴 Flashcard Deck Generator\nActive Recall Flip Cards]
        X --> Y4[📄 Executive Study Guide\nChapter Summaries, Key Terms & Prompts]
    end
```

---

## 🔬 Detailed Technical Workflow Breakdown

### Phase 1: Streamed Document Ingestion & Instant Deduplication
1. **Stream Upload**: Files up to 50MB (PDF, DOCX, PPTX, PNG, JPG) are streamed asynchronously to local temporary disk storage.
2. **SHA-256 Fingerprinting**: The SHA-256 checksum of the file content is calculated immediately upon upload.
3. **Instant Deduplication Check**: The system queries ChromaDB metadatas for matching SHA-256 hashes:
   - **If Match Found**: Extraction, OCR, chunking, and embedding steps are **completely skipped**. Existing document IDs and chunk indexes are returned instantly in **~10ms**.
   - **If New File**: The pipeline proceeds to validation and extraction.

### Phase 2: Multi-Format Extraction & Preprocessed OCR Engine
1. **Native Text Extraction**:
   - **PDFs**: Page-by-page text extraction via `pypdf`.
   - **Word (`.docx`)**: Structural paragraph and heading extraction via `python-docx`.
   - **PowerPoint (`.pptx`)**: Slide-by-slide title, text box, and shape extraction via `python-pptx`.
2. **OpenCV + Tesseract 5.0 OCR Pipeline**:
   - Applied automatically to images (`.png`, `.jpg`, `.jpeg`) or scanned PDFs with empty native text layers.
   - **Preprocessing**: Grayscale conversion, CLAHE (Contrast Limited Adaptive Histogram Equalization), OpenCV deskewing, and Gaussian noise reduction.
   - **Multilingual Recognition**: Tesseract OCR with per-block confidence scoring and multi-language support (14 Indian languages + English).

### Phase 3: Text Normalization & Dynamic Token Chunking
1. **Text Processing Pipeline**:
   - **Unicode NFC Normalization**: Removes zero-width Devanagari characters and normalizes Unicode representations.
   - **Artifact Removal**: Strips control characters, collapses whitespace, and cleans broken line wraps.
   - **Abbreviation Expansion**: Expands 300+ common academic and technical abbreviations (e.g., `Prof.` → `Professor`, `e.g.` → `for example`).
   - **Lightweight Entity Extraction**: Regex extraction of emails, URLs, dates, phone numbers, and key academic concepts.
2. **Page-Aware Chunking**:
   - Splits document text into **512-token chunks** while preserving page boundaries and slide numbers.
   - Attaches original metadata (`doc_id`, `original_filename`, `format`, `pages`, `page_range`, `file_hash`) to every chunk.

### Phase 4: Vector Storage & Hybrid Retrieval Fusion
1. **Dense Vector Embeddings**: Chunks are embedded into 768-dimensional L2-normalized vector space using Ollama's `nomic-embed-text` embedding model.
2. **Persistent Storage**: Stored in a ChromaDB collection with cosine distance metrics.
3. **Hybrid Search Fusion (RRF)**:
   - Combines **BM25 Okapi lexical keyword search** with **Semantic Vector similarity search**.
   - Fused using **Reciprocal Rank Fusion (RRF)** with configurable weighting ($\alpha = 0.5$ default).

### Phase 5: RAG Generation & Multi-Signal Confidence Scoring
1. **Prompt Assembly & Token Budgeting**:
   - Enforces token budgets (system prompt + context chunks + user question $\le$ 8,192 tokens).
   - Injects source labels (`[Source 1: Slide_3.pptx, pages 2–3]`).
2. **Optimized Inference**:
   - Generates answers using `qwen2.5-coder:7b` with low temperature ($0.1$) for high factual precision.
   - **Fail-Fast Timeout Guard**: Enforces a 45-second timeout. If the LLM cold-starts or times out, Exam Buddy seamlessly returns **Friendly Fallback Mode** with top document excerpts.
3. **4-Signal Composite Confidence Scoring**:
   - 📊 **Retrieval Quality (40%)**: Average cosine similarity of top retrieved chunks.
   - 🧠 **LLM Response Quality (35%)**: Evaluates length, completeness, and penalizes hedging language.
   - 👁️ **OCR Confidence (15%)**: Average confidence score from Tesseract OCR blocks.
   - 🔍 **Query Entity Coverage (10%)**: Percentage of query keywords present in retrieved context.
   - Flags responses with confidence $< 65.0\%$ for student review.

---

## 📚 Interactive Study Assistant Tools

| Tool Mode | Description | Key Output |
| :--- | :--- | :--- |
| 💬 **Study Chat** | Interactive conversational RAG Q&A over selected study materials or general academic questions. | Answers with exact page/slide range citations and confidence metrics. |
| 📝 **Practice Quiz** | Auto-generates multiple-choice practice tests on any uploaded document or custom subject topic. | MCQs with options A/B/C/D, answer keys, explanations, and instant score tracking. |
| 🎴 **Flashcard Deck** | Interactive flip cards for active recall and revision. | Concept/definition cards with category labels and flip controls. |
| 📄 **Executive Study Guide** | Synthesizes lecture slides and notes into structured revision guides. | Chapter summary, key terminology table, main takeaways, and essay prompts. |

---

## ⚡ Quick Start (Windows)

Simply double-click **`run_app.bat`** or run in your terminal:

```cmd
run_app.bat
```

This automatically:
1. Activates the Python virtual environment (`.venv`)
2. Launches the **Exam Buddy FastAPI Backend** on `http://localhost:8000` (Swagger UI at `http://localhost:8000/docs`)
3. Launches the **Exam Buddy Streamlit UI** on `http://localhost:8501`

---

## 🛠️ Prerequisites & Installation

1. **Python 3.10+**
2. **Ollama** (for local LLM generation & vector embeddings):
   - Download from [https://ollama.ai](https://ollama.ai)
   - Pull the recommended hardware-optimized models (optimized for RTX 3050 / 16GB RAM):
     ```bash
     ollama pull qwen2.5-coder:7b
     ollama pull nomic-embed-text
     ```
3. **Tesseract OCR 5.0** (optional, for image & scanned PDF processing):
   - Windows installer: [UB-Mannheim Tesseract Wiki](https://github.com/UB-Mannheim/tesseract/wiki)

---

## 🔌 API Endpoint Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/ingest` | Upload and ingest document (PDF, DOCX, PPTX, PNG, JPG) with deduplication. |
| `POST` | `/api/v1/query` | Execute synchronous RAG Q&A query over uploaded materials. |
| `POST` | `/api/v1/study/quiz` | Generate multiple-choice practice quiz questions. |
| `POST` | `/api/v1/study/flashcards` | Generate concept/definition flashcard deck. |
| `POST` | `/api/v1/study/guide` | Generate structured chapter study guide and executive summary. |
| `GET` | `/api/v1/query/documents` | List all ingested documents stored in ChromaDB. |
| `DELETE`| `/api/v1/query/documents/{doc_id}`| Delete a document and all its vector chunks from storage. |
| `GET` | `/health` | System health check and model liveness probe. |

---

## 🧪 Testing & Quality Assurance

Run the complete automated pytest test suite:

```bash
.venv\Scripts\activate
pytest tests/ -v
```

All **94 unit and integration tests** pass cleanly with 100% test coverage over mocked LLM, vector store, deduplication, OCR, and study engine components.
