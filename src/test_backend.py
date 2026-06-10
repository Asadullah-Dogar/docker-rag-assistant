"""
Backend test v3 — confirms reduced context fixes the timeout.
Run:  python src\test_backend.py
"""
import os, sys, json, requests
sys.path.insert(0, os.path.dirname(__file__))

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"]     = "False"

OLLAMA_URL = "http://localhost:11434"
MAX_CHUNK_CHARS = 600   # ~150 tokens per chunk (was 500 tokens = ~2000 chars)
TOP_K = 2               # 2 chunks × 600 chars = ~1200 chars context (was 7615!)


def stream_test(prompt: str, label: str, timeout_secs: int = 300):
    print(f"\n>>> {label}")
    print(f"    Prompt length: {len(prompt)} chars  (~{len(prompt)//4} tokens)")
    url = f"{OLLAMA_URL}/api/generate"
    payload = {
        "model": "llama3",
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_ctx": 2048,    # matches Streamlit app exactly
            "num_predict": 400  # matches Streamlit app exactly
        }
    }
    try:
        with requests.post(url, json=payload, stream=True,
                           timeout=(10, timeout_secs)) as resp:
            print(f"    HTTP {resp.status_code}")
            resp.raise_for_status()
            full = ""
            first_token = True
            for raw in resp.iter_lines():
                if not raw:
                    continue
                try:
                    chunk = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                delta = chunk.get("response") or ""
                if delta:
                    if first_token:
                        print("    [First token received ✓]")
                        first_token = False
                    print(delta, end="", flush=True)
                    full += delta
                if chunk.get("done"):
                    print()
                    break
            if full.strip():
                print(f"\n✅ Got {len(full)} chars back.")
                return True
            else:
                print("\n❌ Empty response!")
                return False
    except requests.exceptions.Timeout:
        print(f"\n❌ Timed out after {timeout_secs}s")
        return False
    except Exception as e:
        print(f"\n❌ {type(e).__name__}: {e}")
        return False


# ── Load index ────────────────────────────────────────────────────────────────
print("=" * 60)
print("Loading ChromaDB index...")
from database import initialize_vector_space
index = initialize_vector_space()
print("✅ Index ready\n")

# ── Retrieve with reduced top_k ───────────────────────────────────────────────
query = "What is a Docker container?"
retriever = index.as_retriever(similarity_top_k=TOP_K)
nodes = retriever.retrieve(query)

# Truncate each chunk to MAX_CHUNK_CHARS
chunks = [n.get_content()[:MAX_CHUNK_CHARS] for n in nodes]
context = "\n\n".join(chunks)

print(f"Retrieved {len(nodes)} chunks, truncated to {MAX_CHUNK_CHARS} chars each")
print(f"Total context: {len(context)} chars (~{len(context)//4} tokens)\n")

rag_prompt = (
    "You are an AI assistant. Answer using ONLY the context below.\n\n"
    f"[CONTEXT]: {context}\n"
    "[QUERY]: What is a Docker container?"
)

print("=" * 60)
print(f"TEST — Reduced context (top_k={TOP_K}, {MAX_CHUNK_CHARS} chars/chunk), timeout=300s")
ok = stream_test(rag_prompt, "Reduced RAG prompt", timeout_secs=300)

if ok:
    print("\n🎉 Backend works with reduced context!")
    print(f"   Fix: use top_k={TOP_K} and truncate chunks to {MAX_CHUNK_CHARS} chars")
else:
    print("\n❌ Still timing out even with reduced context.")
    print("   Your CPU may be too slow for this model.")
    print("   Consider: ollama pull llama3.2:1b  (much faster 1B model)")
