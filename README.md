# RAG QA Assistant

A Retrieval-Augmented Generation (RAG) pipeline that answers questions over a collection of PDF documents. PDFs are chunked, embedded with SentenceTransformer, stored in ChromaDB, and queried at runtime — relevant chunks are passed as context to a Perplexity LLM to generate grounded answers with source citations.

---

## How it works

```
PDFs (data/)
    │
    ▼
PyPDFLoader → RecursiveCharacterTextSplitter (chunks)
    │
    ▼
SentenceTransformer (all-MiniLM-L6-v2) → embeddings
    │
    ▼
ChromaDB (persistent vector store)
    │
    ▼
Query → embed query → cosine similarity search → top-k chunks
    │
    ▼
Perplexity LLM (sonar) → answer with citations
```

1. **Ingest** — PDFs in `data/` are loaded page by page, split into 1000-token chunks with 200-token overlap, and embedded
2. **Store** — Embeddings are persisted to ChromaDB so ingestion only runs once
3. **Retrieve** — A query is embedded and the top-k most similar chunks are returned via cosine similarity
4. **Generate** — Retrieved chunks are injected into a prompt and sent to Perplexity's API; the answer is returned with source file and page citations

---

## Tech Stack

| Component | Library |
|-----------|---------|
| PDF loading | LangChain + PyPDF |
| Text splitting | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` (384-dim) |
| Vector store | ChromaDB (local persistent) |
| LLM | Perplexity API (`sonar` model) |
| Env management | python-dotenv |

---

## File Structure

```
RAG demo/
├── main.py          # Entry point: interactive QA loop or single query
├── ingest.py        # PDF loading, chunking, embedding, storing to ChromaDB
├── retriever.py     # EmbeddingManager, VectorStore, RAGRetriever classes
├── llm.py           # PerplexityLLM wrapper
├── pipeline.py      # RAGPipeline: retrieves context + generates answer with citations
├── requirements.txt
└── data/            # Place your PDFs here; ChromaDB also persists here
```

---

## How to Run

### Install dependencies

```bash
cd "RAG demo"
pip install -r requirements.txt
```

### Set your API key

Create a `.env` file in the `RAG demo/` directory:

```
PERPLEXITY_API_KEY=your_key_here
```

Get a free key at [perplexity.ai](https://www.perplexity.ai/).

### Add PDFs

Drop any PDF files into `RAG demo/data/`.

### Run

**Interactive mode** (auto-ingests on first run):
```bash
python main.py
```

**Force re-ingest** (if you added new PDFs):
```bash
python main.py --ingest
```

**Single question:**
```bash
python main.py --query "What is attention mechanism in transformers?"
```

### Example output

```
Question: What is attention mechanism in transformers?

Answer:
The attention mechanism maps a query and a set of key-value pairs to an output
computed as a weighted sum of values. The weights are computed using a compatibility
function of the query with the corresponding keys.

Sources:
[1] attention.pdf (page 2, score 0.4821)
[2] attention.pdf (page 3, score 0.3914)
```
