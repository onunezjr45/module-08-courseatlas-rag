"""CourseAtlas study chat: Streamlit UI for the containerized RAG backend."""
import streamlit as st
from api_client import ApiError, RagClient

st.set_page_config(page_title="CourseAtlas | Study Assistant", page_icon="📚", layout="wide")
api = RagClient()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "notice" not in st.session_state:
    st.session_state.notice = None


def render_answer(payload):
    """Display actual model text, retrieval confidence, evidence and warnings."""
    st.markdown(payload["answer"])
    confidence = str(payload.get("confidence", "low")).capitalize()
    st.caption(f"Retrieval confidence: {confidence} · {payload.get('chunks_retrieved', 0)} chunks · {payload.get('model', 'Unknown model')}")
    for warning in payload.get("warnings", []):
        st.warning(warning)
    sources = payload.get("sources", [])
    if sources:
        st.markdown("**Retrieved sources**")
        for source in sources:
            label = source.get("label", "?")
            filename = source.get("source_file", "Unknown source")
            distance = source.get("distance")
            score = f"{distance:.4f}" if isinstance(distance, (int, float)) else "n/a"
            title = f"[{label}] {filename} · Chunk {source.get('chunk_index', '?')} · Distance {score}"
            with st.expander(title, expanded=False):
                st.text(source.get("text", ""))
    elif not payload.get("error"):
        st.caption("No source chunks returned.")
    # Never manufacture inline citations when Ollama omitted them.


with st.sidebar:
    st.header("Knowledge base")
    if st.button("Re-index Documents", type="primary", use_container_width=True):
        with st.spinner("Loading and indexing course documents..."):
            try:
                indexed = api.ingest()
                st.session_state.notice = ("success", f"Indexed {indexed['document_count']} documents and {indexed['chunk_count']} chunks.")
            except (ApiError, KeyError) as exc:
                st.session_state.notice = ("error", str(exc))
    if st.session_state.notice:
        kind, message = st.session_state.notice
        if kind == "success":
            st.success(message)
        else:
            st.error(message)
        st.session_state.notice = None

    st.button("Refresh status", use_container_width=True)
    health = {}
    stats = {}
    try:
        health = api.health()
    except ApiError as exc:
        st.error(str(exc))
    if health.get("status") == "ok":
        st.success("Backend, ChromaDB and Ollama connected")
    elif health:
        st.warning("Backend running; a dependency is unavailable.")
        for detail in health.get("details", []):
            st.caption(detail)
    try:
        stats = api.stats()
    except ApiError as exc:
        st.warning(str(exc))
    left, right = st.columns(2)
    left.metric("Documents", stats.get("document_count", "—"))
    right.metric("Chunks", stats.get("chunk_count", "—"))
    if stats:
        st.caption(f"LLM: {stats.get('model', 'Unknown')}")
        st.caption(f"Embedding: {stats.get('embedding_model', 'Unknown')}")
    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
    st.caption("Confidence reflects retrieval strength, not a guarantee of factual accuracy.")

st.title("CourseAtlas | Study Assistant")
st.caption("Ask a question about your course notes. Review the retrieved sources behind each answer.")

ready = health.get("status") == "ok" and stats.get("chunk_count", 0) > 0
if health.get("status") == "ok" and not stats.get("chunk_count"):
    st.info("Click Re-index Documents in the sidebar before asking a question.")
elif not ready:
    st.info("Wait for the services and model to be ready, then select Refresh status.")

if not st.session_state.messages and ready:
    st.markdown("Try asking: **Which Python library validates request body fields in FastAPI?**")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["text"])
        elif message.get("error"):
            st.error(message["error"])
        else:
            render_answer(message["payload"])

question = st.chat_input("Ask about your course notes", max_chars=1000, disabled=not ready)
if question and question.strip():
    st.session_state.messages.append({"role": "user", "text": question.strip()})
    with st.chat_message("user"):
        st.markdown(question.strip())
    with st.chat_message("assistant"):
        with st.spinner("Retrieving course notes and generating an answer..."):
            try:
                payload = api.ask(question)
                st.session_state.messages.append({"role": "assistant", "payload": payload})
                render_answer(payload)
            except ApiError as exc:
                st.session_state.messages.append({"role": "assistant", "error": str(exc)})
                st.error(str(exc))
