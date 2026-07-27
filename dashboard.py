import streamlit as st
import requests
import json

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Agentic RAG Pipeline",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Agentic RAG Pipeline")
st.caption("LangGraph · Pinecone · Claude API · LLM-as-a-Judge")

st.divider()

# --- Sidebar ---
with st.sidebar:
    st.header("Pipeline Controls")

    if st.button("📥 Load Sample Documents", type="primary"):
        with st.spinner("Ingesting documents..."):
            response = requests.post(f"{API_BASE}/ingest/samples")
            if response.status_code == 200:
                st.success("3 documents ingested into Pinecone")
            else:
                st.error("Failed to ingest")

    st.divider()

    # Index stats
    try:
        stats = requests.get(f"{API_BASE}/index/stats").json()
        st.metric("Vectors in Pinecone", stats["total_vectors"])
        st.metric("Embedding Dimension", stats["dimension"])
    except:
        st.warning("API not reachable")

    st.divider()

    st.markdown("**Pipeline Flow:**")
    st.markdown("""
    1. 🔎 Retrieval Agent
    2. 🤖 RAG Agent
    3. ⚖️ Judge Agent
    4. 🔄 Retry if score < 7
    """)

# --- Main area ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Ask a Question")
    query = st.text_area(
        "Enter your query:",
        placeholder="What is RAG and how does it work?",
        height=100,
    )

    run = st.button("Run Pipeline", type="primary")

if run and query.strip():
    with st.spinner("Running agentic pipeline..."):
        try:
            response = requests.post(
                f"{API_BASE}/query",
                json={"query": query},
                timeout=60,
            )
            result = response.json()

            # --- Pipeline status ---
            st.divider()

            status_col1, status_col2, status_col3, status_col4 = st.columns(4)
            status_col1.metric("Judge Score", f"{result['judge_score']}/10")
            status_col2.metric("Status", result['status'].upper())
            status_col3.metric("Retries", result['retry_count'])
            status_col4.metric("Sources Found", len(result['sources']))

            st.divider()

            # --- Answer ---
            st.subheader("Answer")
            if result['judge_score'] >= 8:
                st.success(result['answer'])
            elif result['judge_score'] >= 7:
                st.info(result['answer'])
            else:
                st.warning(result['answer'])

            # --- Judge feedback ---
            if result['judge_feedback']:
                with st.expander("⚖️ Judge Evaluation"):
                    score = result['judge_score']
                    color = "green" if score >= 8 else "orange" if score >= 7 else "red"
                    st.markdown(f"**Score: :{color}[{score}/10]**")
                    st.write(result['judge_feedback'])

            # --- Sources ---
            with st.expander("📚 Retrieved Sources"):
                for i, source in enumerate(result['sources']):
                    st.markdown(f"**{i+1}. {source['source']}**")
                    st.caption(f"Relevance score: {source['score']:.4f}")
                    st.divider()

            # --- Raw JSON ---
            with st.expander("🔧 Raw Pipeline Output"):
                st.json(result)

        except requests.exceptions.Timeout:
            st.error("Request timed out — pipeline took too long")
        except Exception as e:
            st.error(f"Error: {str(e)}")

elif run and not query.strip():
    st.warning("Please enter a query first")

# --- Custom document ingestion ---
st.divider()
st.subheader("📄 Ingest Custom Document")

col3, col4 = st.columns([2, 1])
with col3:
    custom_text = st.text_area(
        "Document text:",
        placeholder="Paste your document text here...",
        height=150,
    )
with col4:
    custom_source = st.text_input("Source name:", value="custom-doc")
    if st.button("Ingest Document"):
        if custom_text.strip():
            with st.spinner("Ingesting..."):
                response = requests.post(
                    f"{API_BASE}/ingest",
                    json={"text": custom_text, "source": custom_source},
                )
                if response.status_code == 200:
                    result = response.json()
                    st.success(f"Ingested {result['chunks']} chunks into Pinecone")
                else:
                    st.error("Failed to ingest document")
        else:
            st.warning("Please enter document text")