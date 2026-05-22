"""
RAG Document Q&A — Streamlit UI
Run:  streamlit run app.py
"""

from pathlib import Path

import streamlit as st

from config import OLLAMA_MODEL
from rag_pipeline import (
    ingest_pdfs, get_llm, build_qa_chain, query_documents,
)
from utils import (
    save_uploaded_files,
    validate_pdf_files,
    get_example_pdf_paths,
)

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="DocMind — RAG Q&A",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* hide default Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0f0f10;
    border-right: 1px solid #1e1e21;
}
section[data-testid="stSidebar"] * { color: #e5e5e5 !important; }
section[data-testid="stSidebar"] .stFileUploader label { color: #a0a0a8 !important; }
section[data-testid="stSidebar"] .stCheckbox label { color: #a0a0a8 !important; }
section[data-testid="stSidebar"] hr { border-color: #2a2a2e !important; }

/* Sidebar metric cards */
[data-testid="stMetric"] {
    background: #18181b;
    border: 1px solid #27272a;
    border-radius: 10px;
    padding: 0.6rem 0.9rem !important;
}
[data-testid="stMetricLabel"]  { font-size: 0.72rem !important; color: #71717a !important; text-transform: uppercase; letter-spacing: 0.05em; }
[data-testid="stMetricValue"]  { font-size: 1.5rem  !important; font-weight: 700 !important; color: #e4e4e7 !important; }

/* ── Status pill ── */
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 0.78rem;
    font-weight: 500;
    padding: 4px 10px;
    border-radius: 9999px;
}
.status-online  { background: #14532d22; color: #4ade80; border: 1px solid #166534; }
.status-offline { background: #7f1d1d22; color: #f87171; border: 1px solid #991b1b; }
.status-dot { width: 7px; height: 7px; border-radius: 50%; }
.dot-online  { background: #4ade80; box-shadow: 0 0 6px #4ade80; }
.dot-offline { background: #f87171; }

/* ── Hero banner ── */
.hero-banner {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #a855f7 100%);
    border-radius: 16px;
    padding: 1.6rem 1.8rem;
    margin-bottom: 1.5rem;
    color: white;
    position: relative;
    overflow: hidden;
    box-shadow: 0 8px 32px #6366f133;
}
.hero-banner::after {
    content: '';
    position: absolute; right: -20px; top: -20px;
    width: 180px; height: 180px;
    background: radial-gradient(circle, #ffffff22 0%, transparent 70%);
    border-radius: 50%;
}
.hero-banner-inner { position: relative; z-index: 1; display: flex; align-items: center; gap: 16px; }
.hero-logo {
    width: 52px; height: 52px;
    background: rgba(255,255,255,0.18);
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 14px;
    display: flex; align-items: center; justify-content: center;
    font-size: 26px;
    backdrop-filter: blur(8px);
}
.hero-title { font-size: 1.55rem; font-weight: 700; margin: 0; letter-spacing: -0.02em; }
.hero-sub   { font-size: 0.88rem; opacity: 0.88; margin: 4px 0 0 0; line-height: 1.5; }
.hero-tags  { display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
.hero-tag {
    font-size: 0.72rem; font-weight: 600;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 9999px;
    padding: 3px 10px;
}

/* ── Loading bar ── */
.loading-bar-wrap {
    background: #f4f4f5;
    border-radius: 8px;
    height: 6px;
    overflow: hidden;
    margin: 0.8rem 0;
}
.loading-bar {
    height: 100%;
    background: linear-gradient(90deg, #6366f1, #a855f7, #6366f1);
    background-size: 200% 100%;
    animation: shimmer 1.4s ease-in-out infinite;
    border-radius: 8px;
    width: 60%;
}
@keyframes shimmer {
    0%   { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}

/* ── Empty state ── */
.empty-steps {
    display: flex;
    gap: 12px;
    justify-content: center;
    flex-wrap: wrap;
    margin: 1.2rem 0 0.6rem 0;
}
.empty-step {
    background: #fafafa;
    border: 1px solid #e4e4e7;
    border-radius: 12px;
    padding: 12px 16px;
    font-size: 0.82rem;
    color: #52525b;
    max-width: 200px;
    text-align: left;
}
.empty-step-num {
    font-size: 0.7rem;
    font-weight: 700;
    color: #6366f1;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 4px;
}
.sample-queries {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: center;
    margin-top: 1rem;
}
.sample-query-chip {
    background: #ede9fe;
    color: #5b21b6;
    border-radius: 9999px;
    padding: 5px 12px;
    font-size: 0.78rem;
    font-weight: 500;
}

/* ── Chat bubbles ── */
.chat-row { display: flex; gap: 12px; margin-bottom: 1.4rem; align-items: flex-start; }
.chat-row.user   { flex-direction: row-reverse; }
.chat-avatar {
    width: 34px; height: 34px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 15px; flex-shrink: 0; font-weight: 600;
}
.avatar-user { background: #6366f1; color: white; }
.avatar-ai   { background: #f4f4f5; color: #18181b; border: 1px solid #e4e4e7; }
.chat-bubble {
    max-width: 76%;
    padding: 12px 16px;
    border-radius: 16px;
    font-size: 0.92rem;
    line-height: 1.65;
}
.bubble-user {
    background: #6366f1;
    color: white;
    border-bottom-right-radius: 4px;
}
.bubble-ai {
    background: #fafafa;
    color: #18181b;
    border: 1px solid #e4e4e7;
    border-bottom-left-radius: 4px;
}
.bubble-ai strong { color: #3f3f46; }
.bubble-ai code {
    background: #f0f0f0;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 0.86em;
    color: #c026d3;
}

/* ── Source cards ── */
.sources-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
}
.source-card {
    background: white;
    border: 1px solid #e4e4e7;
    border-radius: 10px;
    padding: 9px 13px;
    font-size: 0.78rem;
    color: #52525b;
    line-height: 1.5;
    max-width: 280px;
    cursor: default;
    transition: border-color 0.15s;
}
.source-card:hover { border-color: #a5b4fc; }
.source-card-header {
    display: flex;
    align-items: center;
    gap: 6px;
    font-weight: 600;
    color: #3f3f46;
    margin-bottom: 4px;
    font-size: 0.8rem;
}
.source-card-body { color: #71717a; font-style: italic; }
.source-pill {
    display: inline-block;
    background: #ede9fe;
    color: #7c3aed;
    border-radius: 6px;
    padding: 1px 6px;
    font-size: 0.7rem;
    font-weight: 600;
}

.empty-state {
    text-align: center;
    padding: 2.5rem 2rem 1.5rem;
    color: #a1a1aa;
}
.empty-state-icon { font-size: 3rem; margin-bottom: 0.8rem; }
.empty-state h3   { font-size: 1.15rem; color: #3f3f46; font-weight: 700; margin-bottom: 0.4rem; }
.empty-state p    { font-size: 0.87rem; line-height: 1.65; color: #71717a; max-width: 480px; margin: 0 auto; }

/* ── Upload button ── */
div.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 0.5rem 1rem !important;
    transition: opacity 0.2s !important;
}
div.stButton > button:hover { opacity: 0.88 !important; }

/* ── Chat input ── */
[data-testid="stChatInput"] textarea {
    border-radius: 12px !important;
    border: 1.5px solid #e4e4e7 !important;
    font-size: 0.93rem !important;
    padding: 12px 16px !important;
    transition: border-color 0.2s;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px #6366f115 !important;
}

/* ── Spinner ── */
.stSpinner > div { border-top-color: #6366f1 !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #d4d4d8; border-radius: 99px; }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
def _init_state() -> None:
    defaults = {
        "vectorstore":      None,
        "llm":              None,
        "qa_chain":         None,
        "processed_files":  [],
        "total_chunks":     0,
        "messages":         [],   # [{role, content, sources}]
        "llm_ready":        False,
        "llm_error":        None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo + brand
    st.markdown("""
    <div style="padding: 0.4rem 0 1.2rem 0; display:flex; align-items:center; gap:10px;">
      <div style="background:linear-gradient(135deg,#6366f1,#8b5cf6);width:36px;height:36px;
                  border-radius:10px;display:flex;align-items:center;justify-content:center;
                  font-size:18px;">🧠</div>
      <div>
        <div style="font-size:1rem;font-weight:700;color:#f4f4f5;letter-spacing:-0.01em;">DocMind</div>
        <div style="font-size:0.72rem;color:#71717a;">RAG Document Q&A</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── LLM status ───────────────────────────────────────────────────────────
    if not st.session_state.llm_ready:
        with st.spinner("Connecting to Ollama…"):
            try:
                st.session_state.llm       = get_llm()
                st.session_state.llm_ready = True
                st.session_state.llm_error = None
            except ConnectionError as e:
                st.session_state.llm_error = str(e)

    if st.session_state.llm_ready:
        st.markdown(
            f'<span class="status-pill status-online">'
            f'<span class="status-dot dot-online"></span>'
            f'🟢 {OLLAMA_MODEL} · Online</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-pill status-offline">'
            '<span class="status-dot dot-offline"></span>'
            '🔴 Ollama · Offline</span>',
            unsafe_allow_html=True,
        )
        with st.expander("How to fix"):
            st.code(f"ollama serve\nollama pull {OLLAMA_MODEL}", language="bash")

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Upload section ────────────────────────────────────────────────────────
    st.markdown('<div style="font-size:0.78rem;font-weight:600;color:#a1a1aa;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.6rem;">Knowledge Base</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    replace = st.checkbox("Replace existing documents", value=False)

    example_paths = get_example_pdf_paths()
    if example_paths and not st.session_state.processed_files:
        if st.button("📚  Load sample documents", use_container_width=True):
            with st.status("Indexing sample PDFs…", expanded=True) as status:
                st.markdown('<div class="loading-bar-wrap"><div class="loading-bar"></div></div>', unsafe_allow_html=True)
                try:
                    vs, n = ingest_pdfs(example_paths, reset=True)
                    st.session_state.vectorstore     = vs
                    st.session_state.total_chunks    = n
                    st.session_state.processed_files = [Path(p).name for p in example_paths]
                    if st.session_state.llm_ready:
                        st.session_state.qa_chain = build_qa_chain(vs, st.session_state.llm)
                    status.update(label="Samples indexed", state="complete")
                    st.toast(f"✅ {len(example_paths)} sample PDFs → {n} chunks", icon="✅")
                    st.rerun()
                except Exception as exc:
                    status.update(label="Indexing failed", state="error")
                    st.toast(f"❌ Sample load failed: {exc}", icon="❌")

    if uploaded:
        errors = validate_pdf_files(uploaded)
        if errors:
            for e in errors:
                st.error(e)
        else:
            if st.button("⚡  Process documents", use_container_width=True):
                with st.status("Processing documents…", expanded=True) as status:
                    st.markdown('<div class="loading-bar-wrap"><div class="loading-bar"></div></div>', unsafe_allow_html=True)
                    try:
                        paths = save_uploaded_files(uploaded)
                        vs, n = ingest_pdfs(paths, reset=replace)
                        st.session_state.vectorstore     = vs
                        st.session_state.total_chunks    = n
                        st.session_state.processed_files = [f.name for f in uploaded]
                        if st.session_state.llm_ready:
                            st.session_state.qa_chain = build_qa_chain(vs, st.session_state.llm)
                        status.update(label="Documents indexed", state="complete")
                        st.toast(f"✅ {len(uploaded)} file(s) → {n} chunks indexed", icon="✅")
                        st.rerun()
                    except Exception as exc:
                        status.update(label="Ingestion failed", state="error")
                        st.toast(f"❌ Ingestion failed: {exc}", icon="❌")

    # ── KB stats ──────────────────────────────────────────────────────────────
    if st.session_state.processed_files:
        st.markdown("<hr>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.metric("Documents", len(st.session_state.processed_files))
        c2.metric("Chunks", st.session_state.total_chunks)

        with st.expander("Indexed files"):
            for name in st.session_state.processed_files:
                st.markdown(f'<div style="font-size:0.8rem;padding:3px 0;color:#a1a1aa;">📄 {name}</div>', unsafe_allow_html=True)

    # ── Actions ───────────────────────────────────────────────────────────────
    st.markdown("<hr>", unsafe_allow_html=True)
    if st.button("🗑  Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Main panel ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <div class="hero-banner-inner">
    <div class="hero-logo">🧠</div>
    <div>
      <p class="hero-title">DocMind — RAG Document Q&A</p>
      <p class="hero-sub">Upload PDFs, ask questions, get grounded answers with page-level citations. 100% local — Ollama + ChromaDB.</p>
      <div class="hero-tags">
        <span class="hero-tag">🔒 Private</span>
        <span class="hero-tag">⚡ Sub-second search</span>
        <span class="hero-tag">📎 Source citations</span>
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Guard rails ───────────────────────────────────────────────────────────────
if not st.session_state.llm_ready:
    st.warning(f"**Ollama is offline.** Run `ollama serve && ollama pull {OLLAMA_MODEL}` in a terminal, then refresh.")

# ── Conversation ──────────────────────────────────────────────────────────────
def _render_sources(sources) -> str:
    """Render source documents as HTML cards."""
    if not sources:
        return ""
    seen, cards = set(), []
    for doc in sources:
        meta   = doc.metadata
        fname  = __import__("pathlib").Path(meta.get("source", "Unknown")).name
        page   = meta.get("page", 0) + 1
        key    = (fname, page)
        if key in seen:
            continue
        seen.add(key)
        snippet = doc.page_content[:110].replace("<", "&lt;").replace(">", "&gt;").strip()
        cards.append(f"""
        <div class="source-card">
          <div class="source-card-header">
            📄 {fname} &nbsp;<span class="source-pill">p.{page}</span>
          </div>
          <div class="source-card-body">"{snippet}…"</div>
        </div>""")
    return f'<div class="sources-row">{"".join(cards)}</div>'


def _render_message(role: str, content: str, sources=None) -> None:
    """Render one chat turn using raw HTML for full style control."""
    is_user = (role == "user")
    avatar_class  = "avatar-user" if is_user else "avatar-ai"
    bubble_class  = "bubble-user" if is_user else "bubble-ai"
    row_class     = "user" if is_user else ""
    avatar_char   = "U" if is_user else "🧠"

    # Convert markdown-ish bold/code to HTML for the AI bubble
    import re
    rendered = content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    rendered = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", rendered)
    rendered = re.sub(r"`(.*?)`",       r"<code>\1</code>",     rendered)
    rendered = rendered.replace("\n", "<br>")

    source_html = _render_sources(sources) if sources and not is_user else ""

    st.markdown(f"""
    <div class="chat-row {row_class}">
      <div class="chat-avatar {avatar_class}">{avatar_char}</div>
      <div>
        <div class="chat-bubble {bubble_class}">{rendered}</div>
        {source_html}
      </div>
    </div>
    """, unsafe_allow_html=True)


# Empty state
if not st.session_state.messages:
    if not st.session_state.processed_files:
        st.markdown("""
        <div class="empty-state">
          <div class="empty-state-icon">📂</div>
          <h3>Your knowledge base is empty</h3>
          <p>Upload PDFs in the sidebar, or click <strong>Load sample documents</strong>
             to try the bundled examples in <code>examples/</code>.</p>
          <div class="empty-steps">
            <div class="empty-step">
              <div class="empty-step-num">Step 1</div>
              Upload PDFs or load samples
            </div>
            <div class="empty-step">
              <div class="empty-step-num">Step 2</div>
              Click ⚡ Process documents
            </div>
            <div class="empty-step">
              <div class="empty-step-num">Step 3</div>
              Ask a question below
            </div>
          </div>
          <p style="margin-top:1rem;font-size:0.8rem;color:#a1a1aa;">Try asking:</p>
          <div class="sample-queries">
            <span class="sample-query-chip">What is RAG?</span>
            <span class="sample-query-chip">Summarize the key findings</span>
            <span class="sample-query-chip">What does page 5 discuss?</span>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="empty-state">
          <div class="empty-state-icon">💬</div>
          <h3>Documents ready — start asking</h3>
          <p>Your PDFs are indexed. Type a question below — every answer cites the exact page it came from.</p>
          <div class="sample-queries">
            <span class="sample-query-chip">What is Retrieval-Augmented Generation?</span>
            <span class="sample-query-chip">How do vector databases work?</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

# Chat history
for msg in st.session_state.messages:
    _render_message(msg["role"], msg["content"], msg.get("sources"))

# ── Input ─────────────────────────────────────────────────────────────────────
can_query = st.session_state.llm_ready and bool(st.session_state.processed_files)

question = st.chat_input(
    "Ask a question about your documents…",
    disabled=not can_query,
)

if question:
    # Append user message
    st.session_state.messages.append({"role": "user", "content": question})
    _render_message("user", question)

    if st.session_state.qa_chain is None:
        error_msg = "⚠️ Please process your documents first (sidebar → ⚡ Process documents)."
        st.session_state.messages.append({"role": "assistant", "content": error_msg})
        _render_message("assistant", error_msg)
    else:
        with st.status("Searching · Generating answer…", expanded=False):
            st.markdown('<div class="loading-bar-wrap"><div class="loading-bar"></div></div>', unsafe_allow_html=True)
            try:
                answer, sources = query_documents(question, st.session_state.qa_chain)
                st.session_state.messages.append({
                    "role":    "assistant",
                    "content": answer,
                    "sources": sources,
                })
                _render_message("assistant", answer, sources)
                st.toast("Answer ready", icon="✅")

            except ValueError as exc:
                st.toast(str(exc), icon="⚠️")
            except Exception as exc:
                err = f"Something went wrong: {exc}"
                st.session_state.messages.append({"role": "assistant", "content": err})
                _render_message("assistant", err)
                st.toast(err, icon="❌")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style="position:fixed;bottom:0;left:0;right:0;height:1px;background:linear-gradient(90deg,#6366f1,#8b5cf6,#ec4899);opacity:0.6;"></div>
<div style="text-align:center;padding:2.5rem 0 0.5rem 0;font-size:0.75rem;color:#a1a1aa;">
  DocMind · LangChain · ChromaDB · Ollama {OLLAMA_MODEL} · all-MiniLM-L6-v2
</div>
""", unsafe_allow_html=True)
