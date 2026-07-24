"""
app.py — HTE Department AI Question Answering System
VJTI AI Hackathon 2026 — Problem Area 3

Built with: CRAG | IBM Granite 4.0 | Groq Llama 3.3 | Gemini Flash | ChromaDB | Tavily
"""

import os
import time
import streamlit as st
import chromadb
from dotenv import load_dotenv
from google import genai as google_genai
import groq as groq_sdk
from tavily import TavilyClient
from sentence_transformers import CrossEncoder
from crag import run_crag

load_dotenv()

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HTE AI Assistant — VJTI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

* { font-family: 'Inter', sans-serif; }

.stApp { background: #0a0f1e; }

.hero {
    background: linear-gradient(135deg, rgba(15,98,254,0.12) 0%, rgba(139,92,246,0.08) 50%, rgba(16,185,129,0.06) 100%);
    border: 1px solid rgba(15,98,254,0.25);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    text-align: center;
}
.hero-title {
    font-size: 2.4rem;
    font-weight: 900;
    background: linear-gradient(135deg, #60a5fa, #a78bfa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
    letter-spacing: -0.03em;
}
.hero-sub {
    font-size: 0.9rem;
    color: #64748b;
    line-height: 1.7;
}
.badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 0.7rem;
    font-weight: 700;
    margin: 3px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.badge-ibm      { background: rgba(5,48,173,0.15);  color: #60a5fa; border: 1px solid rgba(5,48,173,0.3); }
.badge-groq     { background: rgba(245,80,54,0.12); color: #f87171; border: 1px solid rgba(245,80,54,0.3); }
.badge-gemini   { background: rgba(66,133,244,0.12);color: #93c5fd; border: 1px solid rgba(66,133,244,0.3); }
.badge-correct  { background: rgba(16,185,129,0.12);color: #34d399; border: 1px solid rgba(16,185,129,0.3); }
.badge-ambiguous{ background: rgba(245,158,11,0.12);color: #fbbf24; border: 1px solid rgba(245,158,11,0.3); }
.badge-incorrect{ background: rgba(239,68,68,0.12); color: #f87171; border: 1px solid rgba(239,68,68,0.3); }

.answer-box {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    margin: 1rem 0;
    line-height: 1.8;
    color: #e2e8f0;
    font-size: 0.92rem;
}
.citation-card {
    background: rgba(15,98,254,0.05);
    border: 1px solid rgba(15,98,254,0.15);
    border-left: 4px solid #3b82f6;
    border-radius: 0 12px 12px 0;
    padding: 0.7rem 1rem;
    margin: 0.4rem 0;
    font-size: 0.82rem;
    color: #93c5fd;
}
.confidence-box {
    border-radius: 12px;
    padding: 0.8rem 1.2rem;
    margin: 0.75rem 0;
    font-size: 0.85rem;
    font-weight: 600;
}
.conf-correct   { background: rgba(16,185,129,0.08);  border: 1px solid rgba(16,185,129,0.2);  color: #34d399; }
.conf-ambiguous { background: rgba(245,158,11,0.08);  border: 1px solid rgba(245,158,11,0.2);  color: #fbbf24; }
.conf-incorrect { background: rgba(239,68,68,0.08);   border: 1px solid rgba(239,68,68,0.2);   color: #f87171; }

.source-link {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
    padding: 0.5rem 0.8rem;
    margin: 0.3rem 0;
    font-size: 0.8rem;
}
.stat-card {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.stat-val   { font-size: 1.6rem; font-weight: 900; color: #60a5fa; }
.stat-label { font-size: 0.68rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.07em; font-weight: 700; }

.section-chip {
    display: inline-block;
    background: rgba(139,92,246,0.1);
    border: 1px solid rgba(139,92,246,0.2);
    color: #a78bfa;
    padding: 2px 10px;
    border-radius: 8px;
    font-size: 0.7rem;
    font-weight: 700;
    margin-right: 0.4rem;
}
.pipeline-step {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 10px;
    padding: 0.6rem 1rem;
    margin: 0.3rem 0;
    font-size: 0.8rem;
    color: #94a3b8;
}
.marathi-box {
    background: rgba(245,158,11,0.05);
    border: 1px solid rgba(245,158,11,0.15);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-top: 1rem;
    color: #fde68a;
    font-size: 0.9rem;
    line-height: 1.8;
}
</style>
""", unsafe_allow_html=True)


# ── Client Initialization ─────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading AI models...")
def load_clients():
    gemini_client = google_genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    groq_client   = groq_sdk.Groq(api_key=os.getenv("GROQ_API_KEY"))
    tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    reranker      = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return gemini_client, groq_client, tavily_client, reranker


@st.cache_resource(show_spinner="Loading knowledge base...")
def load_collection():
    client     = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_collection(name="hte_docs")
    return collection


# ── Session State ─────────────────────────────────────────────────────────────

def _init_state():
    defaults = {
        "chat_history":  [],
        "last_result":   None,
        "query_count":   0,
        "show_pipeline": False,
        "translate":     False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Sample Questions ──────────────────────────────────────────────────────────

SAMPLE_QUESTIONS = [
    "What is the fee structure for engineering colleges in Maharashtra?",
    "What are the eligibility criteria for DPIIT startup recognition?",
    "How does the MSBTE conduct examinations for diploma students?",
    "What are the faculty recruitment rules for AICTE-approved colleges?",
    "What scholarship schemes are available for HTE students?",
    "What is the process for college affiliation in Maharashtra?",
    "What are the infrastructure requirements for starting a new engineering college?",
    "How to apply for NAAC accreditation?",
]


# ── Render Functions ──────────────────────────────────────────────────────────

def render_hero():
    st.markdown("""
    <div class="hero">
        <div class="hero-title">🎓 HTE AI Assistant</div>
        <div style="font-size:1rem;color:#94a3b8;font-weight:600;margin-bottom:0.5rem">
            Maharashtra Higher & Technical Education Department
        </div>
        <div class="hero-sub">
            Ask any question about HTE policies, admissions, fees, exams, faculty rules,<br>
            scholarships, and affiliated colleges — grounded in official government documents.
        </div>
        <div style="margin-top:1rem">
            <span class="badge badge-ibm">IBM Granite 4.0</span>
            <span class="badge badge-groq">Groq Llama 3.3</span>
            <span class="badge badge-gemini">Gemini Flash</span>
            <span class="badge badge-correct">CRAG Pipeline</span>
            <span class="badge badge-ambiguous">ChromaDB</span>
            <span class="badge badge-incorrect">Tavily Search</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_confidence_box(confidence: str, action: str):
    conf_map = {
        "CORRECT":   ("conf-correct",   "✅ HIGH CONFIDENCE",   "Answer grounded in official HTE documents"),
        "AMBIGUOUS": ("conf-ambiguous", "⚠️ MEDIUM CONFIDENCE", "Answer uses documents + live web data"),
        "INCORRECT": ("conf-incorrect", "🌐 WEB GROUNDED",      "Answer sourced from live government websites"),
    }
    cls, label, desc = conf_map.get(confidence, ("conf-incorrect", "UNKNOWN", ""))
    st.markdown(
        f'<div class="confidence-box {cls}">'
        f'<span style="font-weight:800">{label}</span> — {desc}'
        f'<div style="font-size:0.75rem;margin-top:0.2rem;opacity:0.8">{action}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_citations(citations: list, metas: list):
    if not citations:
        return
    st.markdown(
        '<div style="font-size:0.75rem;font-weight:700;color:#64748b;'
        'text-transform:uppercase;letter-spacing:0.07em;margin:0.75rem 0 0.4rem">📚 Source Documents</div>',
        unsafe_allow_html=True,
    )
    seen = set()
    for meta in metas[:5]:
        src = meta.get("source", "")
        cat = meta.get("category", "")
        if src and src not in seen:
            seen.add(src)
            st.markdown(
                f'<div class="citation-card">'
                f'📄 <strong>{src}</strong>'
                f'<span class="section-chip">{cat}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_source_links(source_links: list):
    if not source_links:
        return
    st.markdown(
        '<div style="font-size:0.75rem;font-weight:700;color:#64748b;'
        'text-transform:uppercase;letter-spacing:0.07em;margin:0.75rem 0 0.4rem">🌐 Web Sources</div>',
        unsafe_allow_html=True,
    )
    for src in source_links[:4]:
        name = src.get("name", "")
        url  = src.get("url", "")
        link = f'<a href="{url}" target="_blank" style="color:#60a5fa;text-decoration:none">{name}</a>' if url else name
        st.markdown(f'<div class="source-link">🔗 {link}</div>', unsafe_allow_html=True)


def render_pipeline_trace(result: dict):
    st.markdown("### 🔬 CRAG Pipeline Trace")
    steps = [
        ("1️⃣ Query Rewriting", f"Gemini Flash → Intent: **{result.get('intent','')}** | Search: *{result.get('search_context','')}*"),
        ("2️⃣ Dense Retrieval", f"Gemini Embedding-001 → ChromaDB → Retrieved **{len(result.get('retrieved_docs',[]))} chunks**"),
        ("3️⃣ Relevance Evaluation", f"CrossEncoder → Max logit: **{max(result.get('raw_logits',[0])):.3f}** → **{result.get('confidence','')}**"),
        ("4️⃣ Context Building", result.get("action", "")),
        ("5️⃣ Answer Synthesis", f"**{result.get('model_used','')}** → Grounded answer with citations"),
    ]
    for title, desc in steps:
        st.markdown(
            f'<div class="pipeline-step"><strong style="color:#e2e8f0">{title}</strong><br>{desc}</div>',
            unsafe_allow_html=True,
        )

    # Relevance scores chart
    if result.get("norm_scores") and result.get("retrieved_docs"):
        import plotly.graph_objects as go
        scores = result["norm_scores"][:8]
        labels = [f"Chunk {i+1}" for i in range(len(scores))]
        colors = ["#34d399" if s > 0.6 else "#fbbf24" if s > 0.3 else "#f87171" for s in scores]

        fig = go.Figure(go.Bar(
            x=labels, y=scores,
            marker_color=colors,
            text=[f"{s:.2f}" for s in scores],
            textposition="outside",
        ))
        fig.update_layout(
            title="Chunk Relevance Scores",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#94a3b8",
            height=280,
            margin=dict(t=40, b=20, l=20, r=20),
            yaxis=dict(range=[0, 1.1], gridcolor="rgba(255,255,255,0.05)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig, use_container_width=True)


def render_sidebar(collection):
    with st.sidebar:
        st.markdown(
            '<div style="font-size:1.1rem;font-weight:800;color:#f1f5f9;margin-bottom:1rem">⚙️ Settings</div>',
            unsafe_allow_html=True,
        )

        # Stats
        try:
            count = collection.count()
            existing = collection.get(include=["metadatas"])
            sources  = set(m.get("source","") for m in existing["metadatas"])
            cats     = set(m.get("category","") for m in existing["metadatas"])

            c1, c2 = st.columns(2)
            c1.markdown(f'<div class="stat-card"><div class="stat-val">{count}</div><div class="stat-label">Chunks</div></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="stat-card"><div class="stat-val">{len(sources)}</div><div class="stat-label">Docs</div></div>', unsafe_allow_html=True)
            st.markdown(f'<div style="font-size:0.72rem;color:#475569;margin-top:0.4rem">Categories: {", ".join(sorted(cats))}</div>', unsafe_allow_html=True)
        except Exception:
            st.info("Knowledge base loading...")

        st.markdown("---")

        # Options
        st.markdown('<div style="font-size:0.8rem;font-weight:700;color:#94a3b8;margin-bottom:0.5rem">OPTIONS</div>', unsafe_allow_html=True)
        translate     = st.toggle("🇮🇳 Show Marathi Translation", value=False)
        show_pipeline = st.toggle("🔬 Show Pipeline Trace", value=False)
        n_results     = st.slider("Chunks to retrieve", 5, 15, 10)

        st.session_state.translate     = translate
        st.session_state.show_pipeline = show_pipeline

        st.markdown("---")

        # Sample questions
        st.markdown('<div style="font-size:0.8rem;font-weight:700;color:#94a3b8;margin-bottom:0.5rem">SAMPLE QUESTIONS</div>', unsafe_allow_html=True)
        for q in SAMPLE_QUESTIONS:
            if st.button(q[:55] + "..." if len(q) > 55 else q, key=f"sq_{hash(q)}", use_container_width=True):
                st.session_state.sample_q = q
                st.rerun()

        st.markdown("---")

        # Stats
        if st.session_state.query_count > 0:
            st.markdown(
                f'<div class="stat-card"><div class="stat-val">{st.session_state.query_count}</div>'
                f'<div class="stat-label">Queries this session</div></div>',
                unsafe_allow_html=True,
            )

        if st.button("🗑️ Clear Chat", use_container_width=True, type="secondary"):
            st.session_state.chat_history = []
            st.session_state.last_result  = None
            st.session_state.query_count  = 0
            st.rerun()

        return n_results


# ── Main App ──────────────────────────────────────────────────────────────────

def main():
    # Load resources
    try:
        gemini_client, groq_client, tavily_client, reranker = load_clients()
        collection = load_collection()
    except Exception as e:
        st.error(f"Failed to initialize: {e}")
        st.stop()

    # Render sidebar
    n_results = render_sidebar(collection)

    # Hero
    render_hero()

    # ── Query Input ───────────────────────────────────────────────────────────
    st.markdown(
        '<div style="font-size:1rem;font-weight:700;color:#f1f5f9;margin-bottom:0.5rem">'
        '💬 Ask a question about HTE policies and regulations</div>',
        unsafe_allow_html=True,
    )

    # Handle sample question click
    default_q = st.session_state.pop("sample_q", "")

    col_input, col_btn = st.columns([5, 1])
    with col_input:
        query = st.text_input(
            "",
            value=default_q,
            placeholder="e.g. What is the fee regulation for Maharashtra engineering colleges?",
            label_visibility="collapsed",
            key="main_query",
        )
    with col_btn:
        submit = st.button("🔍 Ask", type="primary", use_container_width=True)

    # ── Process Query ─────────────────────────────────────────────────────────
    if submit and query.strip():
        st.session_state.query_count += 1

        with st.spinner("🤖 Processing your question through the CRAG pipeline..."):
            # Show pipeline steps live
            p1 = st.empty()
            p1.markdown('<div class="pipeline-step">⏳ Step 1: Rewriting query with Gemini Flash...</div>', unsafe_allow_html=True)
            time.sleep(0.3)

            result = run_crag(
                query=query.strip(),
                gemini_client=gemini_client,
                collection=collection,
                reranker=reranker,
                granite_client=None,
                groq_client=groq_client,
                tavily_client=tavily_client,
                translate=st.session_state.translate,
            )
            p1.empty()

        # Save to history
        st.session_state.last_result = result
        st.session_state.chat_history.append({
            "query":  query.strip(),
            "result": result,
        })

        st.rerun()

    # ── Display Results ───────────────────────────────────────────────────────
    if st.session_state.last_result:
        result = st.session_state.last_result

        # Confidence + action
        render_confidence_box(result["confidence"], result["action"])

        # Intent + model badges
        intent     = result.get("intent", "")
        model_used = result.get("model_used", "")
        st.markdown(
            f'<div style="margin-bottom:0.75rem">'
            f'<span class="badge badge-ibm">Intent: {intent}</span>'
            f'<span class="badge badge-groq">Model: {model_used}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Tabs
        tab1, tab2, tab3, tab4 = st.tabs(["💬 Answer", "📚 Sources", "🇮🇳 Marathi", "🔬 Pipeline"])

        with tab1:
            st.markdown(
                f'<div class="answer-box">{result["answer"].replace(chr(10), "<br>")}</div>',
                unsafe_allow_html=True,
            )

        with tab2:
            render_citations(result["citations"], result["doc_metas"])
            render_source_links(result["source_links"])
            if not result["citations"] and not result["source_links"]:
                st.info("No specific sources to display.")

        with tab3:
            if result.get("marathi_answer"):
                st.markdown(
                    f'<div class="marathi-box">{result["marathi_answer"].replace(chr(10), "<br>")}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("Enable 'Show Marathi Translation' in the sidebar to see the Marathi version.")
                if st.button("🇮🇳 Translate Now", type="secondary"):
                    with st.spinner("Translating to Marathi..."):
                        from crag import node_translate_to_marathi
                        marathi = node_translate_to_marathi(result["answer"], gemini_client)
                        st.session_state.last_result["marathi_answer"] = marathi
                        st.rerun()

        with tab4:
            if st.session_state.show_pipeline:
                render_pipeline_trace(result)
            else:
                st.info("Enable 'Show Pipeline Trace' in the sidebar to see the full CRAG pipeline details.")
                if st.button("🔬 Show Pipeline Trace", type="secondary"):
                    st.session_state.show_pipeline = True
                    st.rerun()

    # ── Chat History ──────────────────────────────────────────────────────────
    if len(st.session_state.chat_history) > 1:
        st.markdown('<hr>', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:0.85rem;font-weight:700;color:#94a3b8;margin-bottom:1rem">📜 Previous Questions</div>',
            unsafe_allow_html=True,
        )
        for item in reversed(st.session_state.chat_history[:-1]):
            conf  = item["result"].get("confidence", "")
            badge = {"CORRECT": "badge-correct", "AMBIGUOUS": "badge-ambiguous", "INCORRECT": "badge-incorrect"}.get(conf, "")
            with st.expander(f"❓ {item['query'][:80]}..."):
                st.markdown(
                    f'<span class="badge {badge}">{conf}</span>'
                    f'<span class="badge badge-ibm">{item["result"].get("intent","")}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="answer-box" style="font-size:0.85rem">'
                    f'{item["result"]["answer"][:800]}...</div>',
                    unsafe_allow_html=True,
                )

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown('<hr>', unsafe_allow_html=True)
    st.markdown(
        '<div style="text-align:center;color:#334155;font-size:0.75rem;padding:0.5rem 0">'
        'HTE AI Assistant — VJTI AI Hackathon 2026 · Problem Area 3<br>'
        'Built with IBM Granite 4.0 · Groq Llama 3.3 · Gemini Flash · CRAG · ChromaDB · Tavily'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()