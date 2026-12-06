import os

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import hmac

import chromadb
import streamlit as st

from rag_astro import generate_answer

# ─────────────────────────────────────────────
# Page config (must be the first Streamlit command)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AstroRAG - Astronomy Assistant",
    page_icon="🌌",
    layout="centered",
)


# ─────────────────────────────────────────────
# Password gate
# ─────────────────────────────────────────────
def get_expected_password() -> str | None:
    """Read APP_PASSWORD from Streamlit secrets, falling back to an environment variable."""
    try:
        password = st.secrets.get("APP_PASSWORD")
    except Exception:  # no secrets.toml available
        password = None
    return password or os.getenv("APP_PASSWORD")


def require_password() -> None:
    """Block the app until the correct password is entered (skipped if none is configured)."""
    expected = get_expected_password()
    if not expected or st.session_state.get("authenticated"):
        return

    st.title("🌌 AstroRAG Assistant")
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), expected.encode()):
            st.session_state["authenticated"] = True
            st.rerun()
        st.error("Wrong password.")
    st.stop()


require_password()


# ─────────────────────────────────────────────
# ChromaDB
# ─────────────────────────────────────────────
@st.cache_resource
def get_chroma_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    return client.get_or_create_collection(name="astro_paper")


collection = get_chroma_collection()


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.title("🌌 AstroRAG Assistant")
st.caption("✨ Created by **Noviardhana**")
st.markdown(
    "Ask a question about astronomy, astrophysics, or cosmology. "
    "The assistant answers based on scientific papers retrieved from **NASA ADS**."
)
st.info(
    "💡 **Introduction:** This application is an experimental project built to test "
    "and learn Streamlit UI development. It was developed based on the final project "
    "for the **Sanbercode Bootcamp 2025**."
)
st.divider()


# ─────────────────────────────────────────────
# Input & answer
# ─────────────────────────────────────────────
query = st.text_area(
    "Enter your question:",
    placeholder="e.g., What is the role of dark matter in galaxy formation?",
    height=100,
)

if st.button("🚀 Get Answer", use_container_width=True):
    if not query.strip():
        st.warning("Please enter a question before submitting.")
    else:
        with st.spinner("Retrieving papers and generating answer... ⏳"):
            try:
                answer = generate_answer(query, collection)
            except Exception as e:
                st.error(f"An error occurred: {e}")
            else:
                st.success("Answer generated successfully!")
                st.subheader("Answer:")
                st.markdown(answer)