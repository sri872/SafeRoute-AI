"""Module 7 — Road Safety Knowledge Assistant (Local TF-IDF RAG)."""
from __future__ import annotations

import streamlit as st

from core.rag_engine import RAG_LABEL, query_safety_knowledge
from utils.helpers import render_page_header

render_page_header("Road Safety Knowledge Assistant (Local RAG)")

st.markdown(
    f'<div class="sr-demo-banner">📚 <b>{RAG_LABEL}</b> — Offline TF-IDF retrieval over local road-safety documents. No external LLM or paid API is used.</div>',
    unsafe_allow_html=True,
)

SAMPLE_QUESTIONS = [
    "Custom Question...",
    "What should I do if the road is flooded?",
    "How should I drive safely over potholes?",
    "What are the safety rules for two-wheeler riders?",
    "What should I do if my vehicle breaks down on a highway?",
    "How should I drive in heavy rain?",
]

q_choice = st.selectbox("Quick Safety Questions", SAMPLE_QUESTIONS)
default_q = "" if q_choice == "Custom Question..." else q_choice
question = st.text_input("Ask a Road Safety Question", value=default_q, placeholder="e.g. What should I do if the road is flooded?")

top_k = st.slider("Passages to Retrieve", 1, 5, 3)

if st.button("Search & Generate Grounded Answer", type="primary"):
    res = query_safety_knowledge(question, top_k=top_k)
    st.subheader("Grounded Answer")
    st.markdown(res["answer"])

    st.subheader("Retrieved Source Passages")
    if not res["retrieved"]:
        st.info("No matching passages found.")
    else:
        for item in res["retrieved"]:
            with st.expander(f"{item['topic']} — {item['source']} (TF-IDF Score: {item['score']})"):
                st.write(item["text"])
