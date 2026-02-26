import streamlit as st
import pickle
from retrieval.reranker import Reranker
from rag.generator import generate_answer
from rag.validator import validate_grounding
from configs.settings import (
    RETRIEVAL_TOP_K,
    RERANK_TOP_K,
    GROUNDING_THRESHOLD
)

from retrieval.hybrid_retriever import HybridRetriever
st.set_page_config(page_title="Swiggy AI Assistant", layout="centered")

@st.cache_resource
def load_retriever():
    return HybridRetriever(vector_store_path="retriever.pkl")

@st.cache_resource
def load_reranker():
    return Reranker()

retriever = load_retriever()
reranker = load_reranker()

st.title("Swiggy Annual Report Assistant")
query = st.text_input("Enter your question:")

if st.button("Search") and query:
    with st.spinner("Retrieving and verifying..."):

        retrieved_chunks = retriever.retrieve(
            query,
            top_k=RETRIEVAL_TOP_K
        )

        top_chunks = reranker.rerank(
            query,
            retrieved_chunks,
            top_k=RERANK_TOP_K
        )

        answer = generate_answer(query, top_chunks)

        if not validate_grounding(
            answer,
            top_chunks,
            threshold=GROUNDING_THRESHOLD
        ):
            answer = "I could not confidently find this information in the Swiggy Annual Report."

        st.subheader("Answer")
        st.info(answer)

        with st.expander("View Retrieved Context"):
            for i, chunk in enumerate(top_chunks):
                st.markdown(f"**Source {i+1} (Page {chunk['metadata']['page']})**")
                st.text(chunk["content"])
                st.markdown("---")