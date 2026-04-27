<div align="center">

<img src="assets/tomriddles_diary_banner.png" alt="TomRiddlesDiary — AI RAG Chatbot" width="100%"/>

# 📖 TomRiddleDiary

**A local-first, intelligent RAG chatbot for querying PDF documents using LLMs**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-green?logo=langchain)](https://www.langchain.com/)
[![Groq](https://img.shields.io/badge/LLM-Groq%20%7C%20LLaMA--3.3--70B-orange)](https://console.groq.com/)
[![Pinecone](https://img.shields.io/badge/VectorDB-Pinecone-purple)](https://www.pinecone.io/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

</div>

---

## What is this?

**TomRiddleDiary** is a command-line RAG (Retrieval-Augmented Generation) chatbot that lets you have conversations with your PDF documents. Drop in any book, research paper, or report — the system ingests it page by page, indexes it in Pinecone, and lets you ask natural language questions, request chapter or page summaries, and export the full chat session as a PDF.

It supports both digital PDFs (text extraction via PyMuPDF) and scanned PDFs (OCR via docTR), automatically detecting which path to use.

---

## Features

- **Hybrid PDF ingestion** — auto-detects digital vs. scanned PDFs and uses text extraction or OCR accordingly
- **Document type detection** — distinguishes books from research papers and applies appropriate section/chapter parsing
- **Smart chapter mapping** — detects chapter headings with confidence scoring; falls back to pseudo-chapters (fixed page spans) if detection fails
- **Page-first retrieval** — every page is a separate indexed unit with metadata (`page`, `chapter`, `section_hint`, `source`)
- **Intelligent query routing** — routes queries by type:
  - `page X` / `pages A to B` → direct page-metadata retrieval
  - `chapter N` → chapter-filtered retrieval
  - `abstract / introduction / conclusion` → section-hint-filtered retrieval
  - `how many pages` → answered directly from corpus metadata
  - all others → semantic similarity search
- **Hierarchical summarisation** — for large chapter/page-range queries, uses a map-reduce strategy over batches of chunks
- **Optional conversation memory** — enable session memory so follow-up questions refer to prior context
- **Chat export** — automatically saves the full session to a styled PDF on exit (`chat_logs/chat_<timestamp>.pdf`)

---

## Architecture

```
TomRiddleDiary/
│
├── main.py              # Entry point — CLI loop, document/memory mode selection
├── config.py            # All configuration constants and environment loading
├── preprocessing.py     # PDF ingestion, OCR, chapter detection, chunking
├── vector_store.py      # Pinecone setup, embeddings, query routing, retrieval
├── chain.py             # LLM chain, prompts, memory, hierarchical summarisation
├── chat_logger.py       # PDF chat export using ReportLab
│
├── documents/           # Drop your PDFs here
├── chat_logs/           # Auto-created; stores exported chat PDFs
├── corpus_meta.json     # Auto-created; stores chapter map and page count per document
└── .env                 # Your API keys (not committed to git)
```

---

## Prerequisites

| Requirement | Details |
|---|---|
| Python | 3.10 or higher |
| GPU | Recommended for OCR (scanned PDFs); CPU works but is slower |
| Pinecone account | Free tier is sufficient — [console.pinecone.io](https://console.pinecone.io/) |
| Groq account | Free tier is sufficient — [console.groq.com](https://console.groq.com/) |

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/TomRiddleDiary.git
cd TomRiddleDiary
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv ragvenv
ragvenv\Scripts\activate

# macOS / Linux
python -m venv ragvenv
source ragvenv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **CUDA users:** Make sure you install the CUDA-compatible version of PyTorch before running `pip install -r requirements.txt`. Get the right command from [pytorch.org/get-started](https://pytorch.org/get-started/locally/).

### 4. Create the `.env` file

Create a file named `.env` in the root of the project with the following contents:

```env
PINECONE_API_KEY=your_pinecone_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

- Get your Pinecone API key at: https://console.pinecone.io/
- Get your Groq API key at: https://console.groq.com/

> ⚠️ Never commit your `.env` file. It is already listed in `.gitignore`.

### 5. Create the documents folder

```bash
mkdir documents
```

Place your PDF files inside the `documents/` folder.

### 6. Configure Pinecone (first-time only)

The system auto-creates the Pinecone index on first run. Verify these match your Pinecone account settings in `config.py`:

```python
PINECONE_INDEX_NAME = "langchainvec"   # Change to your preferred index name
PINECONE_CLOUD      = "aws"            # or "gcp" depending on your plan
PINECONE_REGION     = "us-east-1"      # Match your Pinecone region
```

---

## Running the chatbot

```bash
python main.py
```

You will be prompted through three steps:

### Step 1 — Document mode

```
Select document mode:
  1 → Upload new document (replaces existing index)
  2 → Add new document to existing index
  3 → Skip upload, use existing index
```

- Choose **1** the very first time or when you want to re-index a new document from scratch
- Choose **2** to add more PDFs to an existing index
- Choose **3** on subsequent runs to skip re-ingestion and go straight to chat

### Step 2 — Memory mode

```
Enable memory? (y/n):
```

- `y` — the chatbot remembers prior turns in the session; useful for follow-up questions like *"in context to chapter 5, what is..."*
- `n` — each query is independent; faster and uses less token context

### Step 3 — Chat

Type your query and press Enter. Example queries:

```
what is the document about? also give its name
how many pages are there in the document
summarize chapter 5
in context to chapter 5 what is the main argument about power?
summarize the main points from page 47 to 98
explain page 2
summarize the abstract
what does the conclusion say?
```

Type `exit` or press `Ctrl+C` to quit. The chat session is automatically saved to `chat_logs/`.

---

## Chat export

Every session is exported to a styled PDF at `chat_logs/chat_<YYYYMMDD_HHMMSS>.pdf`. The PDF includes:

- Session metadata (date, model name, turn count)
- Each turn formatted with **You** and **Assistant** labels
- Inline formatting preserved (bold, bullets, numbered lists)

---

## Configuration reference

All settings are in `config.py`:

| Variable | Default | Description |
|---|---|---|
| `DOCUMENT_PATH` | `documents/` | Folder where PDFs are read from |
| `CHUNK_SIZE` | `1200` | Max characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks |
| `TOP_K` | `10` | Number of chunks retrieved per semantic query |
| `PSEUDO_CHAPTER_PAGE_SPAN` | `30` | Pages per pseudo-chapter when real chapters cannot be detected |
| `EMBEDDING_MODEL` | `BAAI/bge-large-en-v1.5` | HuggingFace embedding model |
| `EMBEDDING_DIMENSIONS` | `1024` | Must match the model output size |
| `PINECONE_INDEX_NAME` | `langchainvec` | Pinecone index name |
| `PINECONE_CLOUD` | `aws` | Pinecone cloud provider |
| `PINECONE_REGION` | `us-east-1` | Pinecone region |
| `PINECONE_METRIC` | `cosine` | Similarity metric |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq model ID |
| `LLM_TEMPERATURE` | `0.3` | LLM temperature |

---

## Requirements

Full dependency list (`requirements.txt`):

```
python-dotenv
pymupdf
torch
tqdm
python-doctr
langchain
langchain-core
langchain-text-splitters
langchain-huggingface
langchain-pinecone
langchain-groq
langchain-classic
pinecone
sentence-transformers
reportlab
huggingface_hub
```

Install with:

```bash
pip install -r requirements.txt
```

---

## Known limitations

- **Chapter detection is heuristic.** If a book uses non-standard heading formats (e.g., standalone chapter numbers with no "Chapter" keyword), the system falls back to pseudo-chapters (fixed page spans). This does not break the chatbot — it just means chapter-routed queries use approximate groupings.
- **Pinecone metadata filters** require that the index was built with the current version of this codebase. If you previously ingested documents without page-level metadata, re-ingest using mode 1.
- **Very large page ranges** (e.g., 100+ pages) may hit Groq token limits during hierarchical summarisation. The system handles this with a map-reduce approach but very large ranges may still be partial.
- **Scanned PDFs** require a CUDA-capable GPU for practical speeds. CPU-only OCR on large documents can take several minutes per document.

---

## Project structure

```
TomRiddleDiary/
├── assets/
│   └── tomriddles_diary_banner.png  # Project banner
├── main.py              # CLI entrypoint
├── config.py            # Constants and environment variables
├── preprocessing.py     # PDF reading, OCR, chapter detection, chunking, corpus metadata
├── vector_store.py      # Pinecone init, embeddings, retrieval, query routing
├── chain.py             # LLM and prompt setup, memory, hierarchical summarisation
├── chat_logger.py       # PDF export of chat sessions
├── requirements.txt     # Python dependencies
├── .env                 # API keys (create manually, not committed)
├── documents/           # Place PDFs here (create manually)
├── chat_logs/           # Auto-created on first export
└── corpus_meta.json     # Auto-created after first ingestion
```
