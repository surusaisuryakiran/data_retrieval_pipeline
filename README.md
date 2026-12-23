# Intelligent Document Retrieval System – Multiple Retrieval Pipelines

An interactive, modular **Retrieval-Augmented Generation (RAG)** workbench built with **Python, Streamlit, LangChain, FAISS, BM25, Plotly, and optional Google Gemini API**.

Upload documents in multiple formats, configure chunking and embedding models, persist a local FAISS vector database, compare **six distinct retrieval pipelines** side by side, and evaluate retrieval quality using real IR metrics (`Precision@K`, `Recall@K`, `MRR`, `NDCG@K`, and latency).

---

## Features

- **Multi-format document ingestion:** Supports `PDF`, `TXT`, `DOCX`, `CSV`, and `Markdown`, including table extraction from DOCX and row formatting from CSV.
- **Configurable processing pipeline:** Tune chunk size, chunk overlap, whitespace normalization, and embedding model provider.
- **Persistent local FAISS vector store:** Exact cosine similarity search (`IndexFlatIP` on L2-normalized vectors) saved locally in `data/index/` with automatic reload on restart.
- **Offline-first design:** Works completely out of the box without a Gemini API key using Local Offline TF-IDF + SVD embeddings, BM25, Hybrid (RRF), MMR, and extractive Contextual Compression.
- **Optional Google Gemini integration:** Enable Gemini embeddings (`models/gemini-embedding-001`), LLM-powered Multi-Query rewriting, LLM Contextual Compression, and grounded cited answer generation (`gemini-3.5-flash-lite`).
- **Six independent retrieval pipelines:**
  1. Dense Vector Retrieval (FAISS)
  2. Sparse Retrieval (BM25Okapi)
  3. Hybrid Retrieval (Weighted Reciprocal Rank Fusion)
  4. MMR (Maximum Marginal Relevance) Retrieval
  5. Multi-Query Retrieval
  6. Contextual Compression Retrieval
- **Interactive side-by-side comparison:** Compare rankings, scores, latency, unique documents retrieved, and Jaccard overlap heatmaps.
- **Honest evaluation dashboard:** Real `Precision@K`, `Recall@K`, `MRR`, `NDCG@K`, `Hit Rate@K`, and latency computed strictly from user-defined ground-truth labels (zero fake scores).
- **One-click sample corpus:** Includes 3 real sample files (`.md`, `.txt`, `.csv`) inside `data/sample_docs/` for immediate testing.

---

## Technology Stack

| Component | Technology |
|---|---|
| Frontend / Dashboard | Streamlit, Plotly |
| RAG Framework | LangChain Core / Community / Text Splitters |
| Vector Database | FAISS (`faiss-cpu`, local persistence) |
| Lexical Search | `rank-bm25` (`BM25Okapi`) |
| Embeddings | Local TF-IDF + SVD (scikit-learn), Google Gemini, optional Sentence Transformers |
| LLM (Optional) | Google Gemini (`gemini-3.5-flash-lite`) via `langchain-google-genai` |
| Document Parsing | `pypdf`, `python-docx`, `pandas` |
| Configuration | `python-dotenv` |

---

## Project Architecture

```text
data_retrieval_pipeline/
├── app.py                        # Main 7-page Streamlit dashboard
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template
├── .gitignore
├── README.md
├── .streamlit/
│   └── config.toml               # Theme & server configuration
├── config/
│   └── settings.py               # Paths, defaults, provider config, key resolver
├── data/
│   ├── uploads/                  # Saved uploaded documents
│   ├── index/                    # Persisted FAISS index, vectors, chunks & manifest
│   └── sample_docs/              # Real sample docs (.md, .txt, .csv)
├── modules/
│   ├── document_loader.py        # PDF, TXT, DOCX, CSV, MD extractors
│   ├── text_processor.py         # Text cleaning & RecursiveCharacterTextSplitter
│   ├── embedding_manager.py      # Offline TF-IDF/SVD, Gemini, Sentence Transformers
│   └── vector_store.py           # FAISS IndexFlatIP build, save, load, cosine search
├── retrieval/
│   ├── base.py                   # Shared RetrievalResult & PipelineResponse dataclasses
│   ├── dense_retriever.py        # Dense FAISS retrieval
│   ├── sparse_retriever.py       # BM25Okapi lexical retrieval
│   ├── hybrid_retriever.py       # Weighted Reciprocal Rank Fusion (RRF)
│   ├── mmr_retriever.py          # Iterative Maximum Marginal Relevance
│   ├── multi_query_retriever.py  # Gemini query expansion (+ optional offline fallback)
│   └── contextual_compression.py # Extractive & optional Gemini LLM compression
├── evaluation/
│   ├── metrics.py                # Precision@K, Recall@K, MRR, NDCG@K, benchmark runner
│   └── comparison.py             # Summary tables, Jaccard overlap & rank matrices
├── utils/
│   ├── gemini_client.py          # Optional Gemini LLM helpers
│   └── helpers.py                # Tokenization, sentence splitting, HTML highlighting
└── tests/
    └── test_pipelines.py         # Automated end-to-end verification suite
```

---

## Installation & Setup (Windows)

### 1. Navigate to the project folder

```powershell
cd data_retrieval_pipeline
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional)* To enable local neural HuggingFace embeddings (`all-MiniLM-L6-v2`):

```powershell
pip install sentence-transformers
```

### 4. Configure Google Gemini API Key (Optional)

Copy `.env.example` to `.env`:

```powershell
copy .env.example .env
```

Edit `.env` and set your key from [Google AI Studio](https://aistudio.google.com/apikey):

```env
GOOGLE_API_KEY=your-actual-key-here
LLM_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=models/gemini-embedding-001
```

> **Note:** The application runs offline without a Gemini API key using Local Offline TF-IDF + SVD embeddings, BM25, Hybrid (RRF), MMR, extractive Contextual Compression, and heuristic Multi-Query fallback. You can also paste an API key temporarily inside the Streamlit sidebar for a single session.

---

## Running the Application

```powershell
python -m streamlit run app.py
```

The dashboard will open in your browser (default: `http://localhost:8501`).

### Running Automated Tests

```powershell
python tests/test_pipelines.py
```

---

## Retrieval Strategies Explained

1. **Dense Vector Retrieval (FAISS)**  
   Encodes chunks and queries into unit-norm vectors and searches with exact cosine similarity (`IndexFlatIP`). Strong for semantic paraphrases; can miss rare codes or return redundant chunks.

2. **Sparse Retrieval (BM25)**  
   Lexical scoring with `BM25Okapi` preserving hyphenated policy codes (e.g., `POL-114`, `SEC-INC-7`). Fast and key-free, ideal for exact terminology; weak on synonyms.

3. **Hybrid Retrieval (RRF)**  
   Runs Dense and BM25 in parallel and fuses rankings via weighted Reciprocal Rank Fusion:  
   `RRF(d) = w_dense / (k + rank_dense(d)) + w_sparse / (k + rank_sparse(d))`

4. **MMR (Maximum Marginal Relevance)**  
   Greedily selects chunks maximizing `λ * sim(q, d) - (1 - λ) * max_sim(d, selected)` to reduce duplicate passages while maintaining relevance.

5. **Multi-Query Retrieval**  
   Expands the user question into multiple alternative queries using Google Gemini (or an optional transparent offline keyword/synonym fallback), executes retrieval for each, deduplicates by `chunk_id`, and merges with RRF.

6. **Contextual Compression Retrieval**  
   Over-fetches `k * multiplier` candidate chunks and filters out irrelevant sentences (either offline via hybrid cosine + lexical sentence scoring, or via Gemini LLM verbatim extraction). Displays both original and compressed text side by side.

---

## Sample Queries (Using Included Sample Corpus)

- `How many annual leave days can I carry over and when do they expire?`
- `What is policy POL-114?` *(highlights BM25 & Hybrid advantage on exact IDs)*
- `What equipment stipend is provided for remote work?`
- `How should security incidents be reported?`
- `Explain Reciprocal Rank Fusion in hybrid retrieval`
- `Compare dense vs sparse retrieval limitations`

---

## Screenshots

*(Add screenshots after running the app locally)*

- `Home Dashboard` — System KPIs and inline SVG RAG architecture diagram
- `Document Processing` — Chunk length histogram, per-document counts, and Chunk Explorer
- `Retrieval Playground` — Highlighted chunks, compression side-by-side diff, and Gemini grounded answer card
- `Pipeline Comparison` — Latency bar chart, unique docs chart, Jaccard overlap heatmap, and rank matrix
- `Evaluation Dashboard` — Real `Precision@K`, `Recall@K`, `MRR`, and `NDCG@K` comparison charts

---

## Troubleshooting

| Issue | Resolution |
|---|---|
| `GOOGLE_API_KEY` not configured | Copy `.env.example` to `.env`, add your key, or enter it in the sidebar. Offline pipelines work without a key. |
| Gemini `temperature` / parameter error | This project intentionally omits deprecated `temperature`/`top_p`/`top_k` params for Gemini 3.5 Flash-Lite. Run `pip install -U langchain-google-genai`. |
| `sentence-transformers` not installed | Optional dependency. Install via `pip install sentence-transformers` or select **Local Offline TF-IDF + SVD** / **Google Gemini**. |
| Evaluation metrics show "Unavailable" | Intentional: add at least one real ground-truth query in the **Evaluation Dashboard** before running the benchmark suite. |
| Re-chunking after restart | Raw uploaded files aren't kept in session across restarts; re-upload files on **Upload Documents** to rebuild with different chunk settings. |
| PDF extracts zero text | Scanned image-only PDFs require OCR before uploading; text-based PDFs extract cleanly via `pypdf`. |
