"""Streamlit app: ask questions about a (fictional) bank's personal loan policy."""
import os

import streamlit as st

from assistant import NOT_FOUND, PolicyIndex, answer, load_sections

st.set_page_config(page_title="Loan Policy Assistant", page_icon="🏦", layout="centered")


@st.cache_resource
def get_index():
    return PolicyIndex(load_sections())


index = get_index()
has_key = bool(os.getenv("ANTHROPIC_API_KEY"))

st.title("🏦 Loan Policy Assistant")
st.caption("Ask about Sample Bank's personal loan policy. Answers come only from the policy document, with the source section shown.")

with st.sidebar:
    st.subheader("Mode")
    st.write("AI answers (LLM)" if has_key else "Search only (no API key found)")
    st.caption("Set ANTHROPIC_API_KEY to get written answers from an LLM. Without it, the app shows the most relevant policy sentences.")
    st.subheader("Try a question")
    examples = [
        "What is the processing fee?",
        "What happens if my credit score is 680?",
        "Can I pay part of my loan early?",
        "What is the penalty if I miss an EMI payment?",
        "Which documents do I need if I am self-employed?",
    ]
    for q in examples:
        if st.button(q, use_container_width=True):
            st.session_state["pending"] = q
    st.divider()
    st.caption("Sample Bank is fictional. This is a practice project, not financial advice.")

if "history" not in st.session_state:
    st.session_state["history"] = []

question = st.chat_input("Ask a loan policy question") or st.session_state.pop("pending", None)
if question:
    st.session_state["history"].append({"role": "user", "content": question})
    result = answer(question, index, use_llm=True)
    st.session_state["history"].append({"role": "assistant", "content": result["answer"], "result": result})

for message in st.session_state["history"]:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        result = message.get("result")
        if result and result["sources"] and result["answer"] != NOT_FOUND:
            with st.expander("Source sections"):
                for hit in result["sources"]:
                    st.markdown(f"**{hit['title']}**  (match score {hit['score']:.2f})")
                    st.caption(hit["text"])
