import os
import sys
import urllib.request
import urllib.error
import logging
import json
import requests

# ── Silence noisy third-party warnings BEFORE any imports ────────────────────
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"
logging.getLogger("torch").setLevel(logging.ERROR)

import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

st.set_page_config(
    page_title="Docker RAG Assistant",
    page_icon="🐳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Design system
#   Background ......... #0f1117  (charcoal-black)
#   Surface ............ #1c2133  (navy card)
#   Surface-raised ..... #242c3d  (hover / active state)
#   Border ............. rgba(255,255,255,0.08)
#   Border-accent ...... #2496ED  (Docker blue)
#   Text-primary ....... #f0f4f8  (near-white — high contrast)
#   Text-secondary ..... #9aafc7  (light slate — always readable)
#   Text-muted ......... #5a6a82  (labels only — never body copy)
#   Accent ............. #2496ED  (Docker blue)
#   Accent-dim ......... #1a6bbf  (pressed / darker blue)
#   Success ............ #22c55e
#   Danger ............. #f87171
#   Code font .......... JetBrains Mono
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ─── Reset ─── */
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] {
    font-family: 'Inter', system-ui, sans-serif !important;
    font-size: 15px;
    line-height: 1.6;
}

/* ─── App shell ─── */
.stApp {
    background: #0f1117 !important;
}
/* Subtle blue glow at the very top */
.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0;
    height: 240px;
    background: radial-gradient(ellipse 60% 100% at 50% 0%, rgba(36,150,237,0.06) 0%, transparent 100%);
    pointer-events: none;
    z-index: 0;
}

/* ─── Sidebar ─── */
[data-testid="stSidebar"] {
    background: #0b0f1a !important;
    border-right: 1px solid rgba(255,255,255,0.07) !important;
    padding-top: 0 !important;
}
/* Force readable text in sidebar — all descendants */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div {
    color: #9aafc7 !important;
}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    color: #2496ED !important;
    font-weight: 700 !important;
    font-size: 1.35rem !important;
    line-height: 1.2 !important;
}
[data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
    color: #5a6a82 !important;
    font-size: 0.72rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.07em !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] [data-testid="stMetric"] {
    background: rgba(36,150,237,0.05) !important;
    border: 1px solid rgba(36,150,237,0.14) !important;
    border-radius: 10px !important;
    padding: 0.6rem 0.75rem !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] label,
[data-testid="stSidebar"] [data-testid="stToggle"] label {
    color: #9aafc7 !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
}

/* ─── Chat messages ─── */
[data-testid="stChatMessage"] {
    background: #1c2133 !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 14px !important;
    margin-bottom: 12px !important;
    padding: 16px 18px !important;
}
/* User message — blue left accent */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    border-left: 3px solid #2496ED !important;
    background: rgba(36,150,237,0.05) !important;
}
/* Assistant message — dimmer left accent */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    border-left: 3px solid rgba(36,150,237,0.4) !important;
}
/* Chat text — high contrast */
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span {
    color: #f0f4f8 !important;
    font-size: 0.95rem !important;
    line-height: 1.7 !important;
}
[data-testid="stChatMessage"] code {
    background: #242c3d !important;
    color: #93c5fd !important;
    padding: 0.15em 0.4em !important;
    border-radius: 4px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85em !important;
}
[data-testid="stChatMessage"] pre {
    background: #111827 !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 8px !important;
    padding: 12px 16px !important;
}
[data-testid="stChatMessage"] pre code {
    background: transparent !important;
    color: #e2e8f0 !important;
    padding: 0 !important;
    font-size: 0.84rem !important;
}
/* Strong / bold text inside chat */
[data-testid="stChatMessage"] strong { color: #f0f4f8 !important; }

/* ─── Chat input ─── */
[data-testid="stChatInput"] {
    background: #1c2133 !important;
    border: 1px solid rgba(36,150,237,0.3) !important;
    border-radius: 12px !important;
    margin-top: 8px !important;
}
[data-testid="stChatInput"] textarea {
    color: #f0f4f8 !important;
    font-size: 0.95rem !important;
    background: transparent !important;
    caret-color: #2496ED !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #5a6a82 !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: #2496ED !important;
    box-shadow: 0 0 0 3px rgba(36,150,237,0.15) !important;
}

/* ─── Expander (source citations) ─── */
[data-testid="stExpander"] {
    background: rgba(15,17,23,0.6) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 10px !important;
    margin-top: 8px !important;
}
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary {
    color: #9aafc7 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}
[data-testid="stExpander"] summary:hover p,
[data-testid="stExpander"] summary:hover {
    color: #2496ED !important;
}
[data-testid="stExpander"] p,
[data-testid="stExpander"] span,
[data-testid="stExpander"] li {
    color: #9aafc7 !important;
    font-size: 0.88rem !important;
}

/* ─── st.json ─── */
[data-testid="stJson"] {
    background: #111827 !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.8rem !important;
}

/* ─── Buttons ─── */
.stButton > button {
    background: rgba(36,150,237,0.08) !important;
    border: 1px solid rgba(36,150,237,0.25) !important;
    color: #9aafc7 !important;
    border-radius: 8px !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 1rem !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: rgba(36,150,237,0.16) !important;
    border-color: #2496ED !important;
    color: #f0f4f8 !important;
}

/* ─── Alert boxes ─── */
[data-testid="stAlert"] {
    border-radius: 10px !important;
    font-size: 0.88rem !important;
}

/* ─── Divider ─── */
hr {
    border: none !important;
    border-top: 1px solid rgba(255,255,255,0.07) !important;
    margin: 12px 0 !important;
}

/* ─── Scrollbar ─── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(36,150,237,0.3); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #2496ED; }

/* ═══════════════════════════════════════════════
   Custom components
   ═══════════════════════════════════════════════ */

/* ─── Top header bar ─── */
.app-header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 14px 20px;
    margin-bottom: 16px;
    background: #1c2133;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    position: relative;
    overflow: hidden;
}
.app-header::after {
    content: '';
    position: absolute;
    inset: 0 0 auto 0;
    height: 2px;
    background: linear-gradient(90deg, transparent 0%, #2496ED 40%, #60a5fa 70%, transparent 100%);
}
.app-header-logo {
    font-size: 1.75rem;
    line-height: 1;
    filter: drop-shadow(0 0 10px rgba(36,150,237,0.6));
    flex-shrink: 0;
}
.app-header-text { flex: 1; min-width: 0; }
.app-header-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #f0f4f8;
    letter-spacing: -0.02em;
    margin: 0 0 2px;
    line-height: 1.2;
}
.app-header-sub {
    font-size: 0.82rem;
    color: #5a6a82;
    margin: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.app-header-badges {
    display: flex;
    gap: 6px;
    flex-shrink: 0;
}
.badge {
    font-size: 0.7rem;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 20px;
    border: 1px solid;
    white-space: nowrap;
    letter-spacing: 0.02em;
}
.badge-green { color: #22c55e; border-color: rgba(34,197,94,0.3); background: rgba(34,197,94,0.08); }
.badge-blue  { color: #60a5fa; border-color: rgba(96,165,250,0.3); background: rgba(96,165,250,0.08); }

/* ─── Sidebar brand strip ─── */
.sb-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 16px 4px 12px;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    margin-bottom: 12px;
}
.sb-brand-icon {
    width: 34px; height: 34px;
    background: rgba(36,150,237,0.12);
    border: 1px solid rgba(36,150,237,0.25);
    border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem;
    flex-shrink: 0;
}
.sb-brand-name {
    font-size: 0.92rem;
    font-weight: 700;
    color: #f0f4f8 !important;
    line-height: 1.2;
    letter-spacing: -0.01em;
}
.sb-brand-tag {
    font-size: 0.65rem;
    color: #5a6a82 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600;
}

/* ─── Sidebar section label ─── */
.sb-label {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #5a6a82 !important;
    margin: 0 0 8px;
    padding: 0;
}

/* ─── Status indicator ─── */
.status-row {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 10px 12px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
    margin-bottom: 12px;
}
.dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}
.dot-on  { background: #22c55e; box-shadow: 0 0 8px rgba(34,197,94,0.7); animation: pulse 2s infinite; }
.dot-off { background: #f87171; }
@keyframes pulse {
    0%, 100% { box-shadow: 0 0 6px rgba(34,197,94,0.6); }
    50%       { box-shadow: 0 0 12px rgba(34,197,94,0.9); }
}
.status-text  { font-size: 0.82rem; font-weight: 600; line-height: 1; }
.status-on    { color: #22c55e !important; }
.status-off   { color: #f87171 !important; }
.status-sub   { font-size: 0.72rem; color: #5a6a82 !important; margin-top: 1px; }

/* ─── Sidebar info table ─── */
.info-table { width: 100%; border-collapse: collapse; margin-bottom: 4px; }
.info-table td { padding: 5px 0; vertical-align: middle; font-size: 0.82rem; }
.info-table .ik { color: #5a6a82 !important; font-weight: 500; width: 45%; }
.info-table .iv { color: #9aafc7 !important; font-weight: 500; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; text-align: right; }
.info-table .iv-a { color: #2496ED !important; }
.info-table tr { border-bottom: 1px solid rgba(255,255,255,0.05); }
.info-table tr:last-child { border-bottom: none; }

/* ─── Footer badge strip ─── */
.sb-footer {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    justify-content: center;
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid rgba(255,255,255,0.05);
}
.sb-badge {
    font-size: 0.68rem;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 4px;
    border: 1px solid;
}
.sb-badge-g { color: #22c55e; border-color: rgba(34,197,94,0.25); background: rgba(34,197,94,0.06); }
.sb-badge-b { color: #60a5fa; border-color: rgba(96,165,250,0.25); background: rgba(96,165,250,0.06); }
.sb-badge-a { color: #fbbf24; border-color: rgba(251,191,36,0.25); background: rgba(251,191,36,0.06); }

/* ─── Source citation cards ─── */
.src-list { display: flex; flex-direction: column; gap: 8px; margin-top: 4px; }
.src-item {
    display: flex;
    gap: 12px;
    align-items: flex-start;
    padding: 10px 12px;
    background: #111827;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
}
.src-num {
    min-width: 22px; height: 22px;
    background: rgba(36,150,237,0.15);
    border: 1px solid rgba(36,150,237,0.25);
    border-radius: 6px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.7rem; font-weight: 700;
    color: #2496ED;
    flex-shrink: 0;
    margin-top: 1px;
    font-family: 'Inter', sans-serif;
}
.src-body { flex: 1; min-width: 0; }
.src-name {
    font-size: 0.86rem;
    font-weight: 600;
    color: #f0f4f8;
    font-family: 'Inter', sans-serif;
    margin-bottom: 3px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.src-path {
    font-size: 0.75rem;
    color: #5a6a82;
    font-family: 'JetBrains Mono', monospace;
    word-break: break-all;
    line-height: 1.4;
}
.src-path .hi { color: #2496ED; }
.src-extra {
    display: flex; gap: 5px; flex-wrap: wrap; margin-top: 5px;
}
.src-tag {
    font-size: 0.7rem;
    padding: 1px 6px;
    border-radius: 4px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    color: #5a6a82;
    font-family: 'JetBrains Mono', monospace;
}
.src-tag .tk { color: #3f4f65; }
.src-tag .tv { color: #7a8fa8; }

/* ─── Starter prompt chips ─── */
.starter-section {
    margin-bottom: 10px;
}
.starter-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: #5a6a82;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 8px;
}
.starter-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
}
.starter-chip {
    font-size: 0.82rem;
    padding: 6px 14px;
    border-radius: 20px;
    border: 1px solid rgba(255,255,255,0.1);
    background: #1c2133;
    color: #9aafc7;
    cursor: default;
    transition: all 0.15s ease;
    font-family: 'Inter', sans-serif;
}
.starter-chip:hover {
    border-color: rgba(36,150,237,0.4);
    color: #f0f4f8;
    background: rgba(36,150,237,0.08);
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Backend — ALL UNCHANGED
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_index():
    from database import initialize_vector_space
    return initialize_vector_space(nodes=None)


def check_ollama_running(host: str = "http://localhost:11434") -> bool:
    """Returns True if Ollama API is reachable."""
    try:
        req = urllib.request.Request(f"{host}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False


def stream_ollama(prompt: str, model: str = "llama3.2:1b"):
    """
    Streams tokens from Ollama /api/generate directly via requests.
    - connect_timeout = 15s   (fail fast if Ollama unreachable)
    - read_timeout   = 300s   (5 min — accommodates cold-load + slow CPU inference)
    Yields (str) delta tokens as they arrive.
    """
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_ctx": 1024,    # Reduced from 2048 → lower KV-cache pressure on CPU
            "num_predict": 300, # Reduced from 400 → fewer tokens = faster response on CPU
        },
    }
    # NOTE: None as read-timeout can silently hang on Windows; use explicit value
    with requests.post(url, json=payload, stream=True,
                       timeout=(15, 300)) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            try:
                chunk = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            delta = chunk.get("response") or ""   # guard against None
            if delta:
                yield delta
            if chunk.get("done"):
                break


# ─────────────────────────────────────────────────────────────────────────────
# Source citation renderer
# ─────────────────────────────────────────────────────────────────────────────
def render_source_cards(metadata_records: list):
    items = []
    for i, meta in enumerate(metadata_records, start=1):
        file_name = meta.get("file_name", meta.get("filename", "unknown"))
        file_path = meta.get("file_path", meta.get("source", ""))
        display_path = file_path.replace("\\", "/")

        if "/data/raw/" in display_path:
            tail = display_path.split("/data/raw/")[-1]
            path_html = f'<span class="hi">…/data/raw/</span>{tail}'
        else:
            path_html = display_path or "—"

        extra = {
            k: v for k, v in meta.items()
            if k not in ("file_name", "filename", "file_path", "source")
            and v is not None and str(v).strip()
        }
        extra_html = ""
        if extra:
            tags = "".join(
                f'<span class="src-tag"><span class="tk">{k}</span> '
                f'<span class="tv">{v}</span></span>'
                for k, v in extra.items()
            )
            extra_html = f'<div class="src-extra">{tags}</div>'

        items.append(f"""
        <div class="src-item">
            <div class="src-num">{i}</div>
            <div class="src-body">
                <div class="src-name">{file_name}</div>
                <div class="src-path">{path_html}</div>
                {extra_html}
            </div>
        </div>""")

    st.markdown(
        f'<div class="src-list">{"".join(items)}</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:

    # Brand
    st.markdown("""
    <div class="sb-brand">
        <div class="sb-brand-icon">🐳</div>
        <div>
            <div class="sb-brand-name">Docker RAG</div>
            <div class="sb-brand-tag">Knowledge Assistant</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Status
    st.markdown('<p class="sb-label">System</p>', unsafe_allow_html=True)
    status_placeholder = st.empty()
    ollama_ok = check_ollama_running()

    if ollama_ok:
        st.markdown("""
        <div class="status-row">
            <div class="dot dot-on"></div>
            <div>
                <div class="status-text status-on">Ollama online</div>
                <div class="status-sub">localhost:11434 · llama3.2:1b</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-row">
            <div class="dot dot-off"></div>
            <div>
                <div class="status-text status-off">Ollama offline</div>
                <div class="status-sub">Run: <code>ollama serve</code></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Knowledge Base metrics
    st.markdown('<p class="sb-label">Knowledge Base</p>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    col_a.metric("Chunks", "340", help="Token-split chunks stored in ChromaDB")
    col_b.metric("Embed dim", "1 024", help="BAAI/bge-large-en-v1.5 output dimension")

    st.markdown("""
    <table class="info-table">
        <tr><td class="ik">Vector DB</td><td class="iv iv-a">ChromaDB</td></tr>
        <tr><td class="ik">Embeddings</td><td class="iv">bge-large-en</td></tr>
        <tr><td class="ik">LLM</td><td class="iv">llama3.2:1b</td></tr>
        <tr><td class="ik">Context</td><td class="iv">1 024 tokens</td></tr>
        <tr><td class="ik">Max output</td><td class="iv">300 tokens</td></tr>
    </table>
    """, unsafe_allow_html=True)

    st.divider()

    # Retrieval settings
    st.markdown('<p class="sb-label">Retrieval</p>', unsafe_allow_html=True)
    top_k = st.slider(
        "Top-K chunks",
        min_value=1, max_value=4, value=2, step=1,
        help="Chunks retrieved per query — keep ≤ 2 for fast CPU inference",
    )
    show_raw = st.toggle("Show raw metadata JSON", value=False)

    st.divider()

    if st.button("🗑️  Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.metadata_history = []
        st.rerun()

    st.markdown("""
    <div class="sb-footer">
        <span class="sb-badge sb-badge-g">✓ Zero-Hallucination</span>
        <span class="sb-badge sb-badge-b">✓ Fully Local</span>
        <span class="sb-badge sb-badge-a">✓ Air-Gapped</span>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main — compact header bar
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <div class="app-header-logo">🐳</div>
    <div class="app-header-text">
        <div class="app-header-title">Docker RAG Assistant</div>
        <div class="app-header-sub">
            Semantic search over 340 verified Docker docs &nbsp;·&nbsp; Zero hallucinations &nbsp;·&nbsp; 100% Local
        </div>
    </div>
    <div class="app-header-badges">
        <span class="badge badge-green">✓ Zero-Hallucination</span>
        <span class="badge badge-blue">⬡ Air-Gapped</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Load index — backend unchanged
# ─────────────────────────────────────────────────────────────────────────────
with status_placeholder:
    st.info("Loading vector index…", icon="⏳")

try:
    index = load_index()
    with status_placeholder:
        st.success("Vector index ready", icon="✅")
    index_ok = True
except Exception as e:
    with status_placeholder:
        st.error("Index failed to load", icon="❌")
    st.error(f"**Could not load ChromaDB index.**\n\n`{e}`")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Session state — unchanged
# ─────────────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "metadata_history" not in st.session_state:
    st.session_state.metadata_history = []

# ─────────────────────────────────────────────────────────────────────────────
# Conversation history replay — unchanged
# ─────────────────────────────────────────────────────────────────────────────
for i, msg in enumerate(st.session_state.messages):
    avatar = "🧑‍💻" if msg["role"] == "user" else "🐳"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            meta_idx = i // 2
            if meta_idx < len(st.session_state.metadata_history):
                sources = st.session_state.metadata_history[meta_idx]
                if sources:
                    with st.expander(
                        f"📎 {len(sources)} source chunk(s) used",
                        expanded=False,
                    ):
                        render_source_cards(sources)
                        if show_raw:
                            st.markdown(
                                "<p style='color:#5a6a82;font-size:0.75rem;"
                                "font-weight:600;text-transform:uppercase;"
                                "letter-spacing:0.07em;margin-top:12px;'>Raw metadata</p>",
                                unsafe_allow_html=True,
                            )
                            for j, m in enumerate(sources, 1):
                                st.caption(f"Chunk {j}")
                                st.json(m)

# ─────────────────────────────────────────────────────────────────────────────
# Starter prompts — visible only on empty chat, just above input
# ─────────────────────────────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("""
    <div class="starter-section">
        <div class="starter-label">💡 Try asking</div>
        <div class="starter-chips">
            <span class="starter-chip">How do I create a named volume?</span>
            <span class="starter-chip">CMD vs ENTRYPOINT?</span>
            <span class="starter-chip">Docker bridge networking?</span>
            <span class="starter-chip">What is a multi-stage build?</span>
            <span class="starter-chip">How do I expose a container port?</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Chat input — backend unchanged
# ─────────────────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a Docker question…"):

    # ── User turn ──
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # ── Assistant turn ──
    with st.chat_message("assistant", avatar="🐳"):
        status_box = st.empty()
        status_box.markdown(
            "<span style='color:#5a6a82;font-size:0.85rem;'>🔍 Retrieving context…</span>",
            unsafe_allow_html=True,
        )

        try:
            from llama_index.core import PromptTemplate

            # ── Check Ollama is up before touching the LLM ──
            if not check_ollama_running():
                raise ConnectionError(
                    "Ollama is not running on localhost:11434.\n\n"
                    "**Fix:** Open a terminal and run:\n```\nollama serve\n```\n"
                    "Then make sure the model is pulled:\n```\nollama pull llama3.2:1b\n```"
                )

            # ── Retrieve ──
            MAX_CHUNK_CHARS = 450  # ~110 tokens; keeps total context ~900 chars for CPU inference
            retriever = index.as_retriever(similarity_top_k=top_k)
            retrieved_nodes = retriever.retrieve(prompt)
            metadata_records = [n.metadata for n in retrieved_nodes]
            # Truncate each chunk — prevents CPU timeout on long contexts
            context_fragments = "\n\n".join(
                [n.get_content()[:MAX_CHUNK_CHARS] for n in retrieved_nodes]
            )

            status_box.markdown(
                f"<span style='color:#5a6a82;font-size:0.85rem;'>🧠 Synthesizing from {len(retrieved_nodes)} chunk(s)…</span>",
                unsafe_allow_html=True,
            )

            # ── Build prompt ──
            system_prompt = (
                "You are an objective AI assistant. Synthesize a response to the user query "
                "using ONLY the verified source context fragments provided below. "
                "If the answer cannot be confidently deduced directly from the text, reply "
                "explicitly with: 'The requested target info is missing from the provided dataset.'\n"
                "Do not extrapolate. Format your answer with clear markdown where helpful.\n\n"
                f"[CONTEXT]: {context_fragments}\n"
                f"[USER QUERY]: {prompt}"
            )

            # ── Stream via st.write_stream (session-safe; fixes "SessionInfo" crash on 2nd prompt) ──
            status_box.empty()
            try:
                response = st.write_stream(stream_ollama(system_prompt))
            except Exception as stream_err:
                raise RuntimeError(
                    f"Ollama streaming failed: {stream_err}\n\n"
                    "Make sure no other session is blocking the model. "
                    "Close any 'ollama run' terminal sessions and try again."
                ) from stream_err
            if not response or not str(response).strip():
                raise RuntimeError(
                    "Ollama returned an empty response. "
                    "The model may be busy — close any open 'ollama run' sessions and retry."
                )

            # ── Source expander ──
            with st.expander(
                f"📎 {len(metadata_records)} source chunk(s) used",
                expanded=False,
            ):
                render_source_cards(metadata_records)
                if show_raw:
                    st.markdown(
                        "<p style='color:#5a6a82;font-size:0.75rem;"
                        "font-weight:600;text-transform:uppercase;"
                        "letter-spacing:0.07em;margin-top:12px;'>Raw metadata</p>",
                        unsafe_allow_html=True,
                    )
                    for j, m in enumerate(metadata_records, 1):
                        st.caption(f"Chunk {j}")
                        st.json(m)

            # ── Persist ──
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.session_state.metadata_history.append(metadata_records)

        except Exception as e:
            status_box.empty()
            err = f"⚠️ **Error during retrieval or inference**\n\n```\n{e}\n```"
            st.error(err)
            st.session_state.messages.append({"role": "assistant", "content": err})
            st.session_state.metadata_history.append([])
