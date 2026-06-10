# 🐳 Docker RAG Assistant

A fully local, zero-hallucination question-answering chatbot over verified Docker documentation. Built with **Streamlit**, **LlamaIndex**, **ChromaDB**, and **Ollama**,  no cloud APIs, no data leaves your machine.

---

## Stack

| Layer | Technology |
|---|---|
| UI | Streamlit 1.36 |
| RAG Framework | LlamaIndex 0.10 |
| Vector Store | ChromaDB (local persistent) |
| Embeddings | `BAAI/bge-large-en-v1.5` (HuggingFace) |
| LLM Runtime | Ollama (`llama3.2:1b`) |

## Features

- **Zero-hallucination** — answers bounded strictly to 340 verified Docker doc chunks
- **Fully local & air-gapped** — ChromaDB, embeddings, and LLM all run on-device
- **CPU-optimized** — tuned context window and chunk sizes for fast inference without a GPU
- **Streaming responses** — token-by-token output via `st.write_stream`
- **Source citations** — every answer shows which doc chunks were used

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start Ollama and pull the model
ollama serve
ollama pull llama3.2:1b

# 3. Build the vector store (first time only)
python src/database.py

# 4. Run the app
streamlit run src/app.py
```

## Project Structure

```
docker-rag-bot/
├── src/
│   ├── app.py          # Streamlit UI + RAG orchestration
│   ├── database.py     # ChromaDB index setup
│   ├── ingest.py       # Document loading, cleaning & chunking
│   └── test_backend.py # Standalone backend validation
├── data/
│   └── raw/            # Docker documentation source files
├── .streamlit/
│   └── config.toml     # Theme config
└── requirements.txt
```

> `data/chroma_db/` (vector store) and `venv/` are git-ignored. Rebuild the vector store after cloning with `python src/database.py`.
