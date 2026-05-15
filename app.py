import streamlit as st
from rag import (
    extract_text_from_pdf,
    chunk_text,
    build_faiss_index,
    retrieve,
    build_prompt,
    ask_groq
)

st.set_page_config(page_title="RAG from Scratch", page_icon="🔍")
st.title("RAG System — Built from Scratch")
st.caption("No LangChain. Custom chunking, FAISS retrieval, cosine similarity.")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        help="Get free key at console.groq.com"
    )
    st.markdown("---")
    st.markdown("**How this works:**")
    st.markdown("1. PDF gets chunked into 500 word chunks")
    st.markdown("2. Each chunk embedded with MiniLM")
    st.markdown("3. FAISS index built for fast retrieval")
    st.markdown("4. Your question embedded and compared")
    st.markdown("5. Top chunks sent to LLM as context")
    st.markdown("---")
    st.markdown("Built from scratch — no LangChain, no LlamaIndex")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    with st.spinner("Reading PDF..."):
        text = extract_text_from_pdf(uploaded_file)
        chunks = chunk_text(text)

    st.success(f"PDF loaded — {len(chunks)} chunks created")

    with st.spinner("Building FAISS index..."):
        index, embeddings = build_faiss_index(chunks)

    st.success("FAISS index ready. Ask your question below.")

    query = st.text_input("Ask a question about the PDF")

    if query:
        if not api_key:
            st.error("Please add your Groq API key in the sidebar")
        else:
            with st.spinner("Retrieving relevant chunks..."):
                retrieved = retrieve(query, chunks, index)

            if not retrieved:
                st.warning("No relevant content found for this question.")
            else:
                with st.expander(f"Retrieved {len(retrieved)} chunks"):
                    for idx, score in retrieved:
                        st.markdown(f"**Chunk {idx}** — similarity: `{score:.3f}`")
                        st.write(chunks[idx])
                        st.markdown("---")

                prompt = build_prompt(query, chunks, retrieved)

                with st.spinner("Generating answer..."):
                    answer = ask_groq(prompt, api_key)

                st.markdown("### Answer")
                st.write(answer)
else:
    st.info("Upload a PDF to get started")