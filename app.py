import streamlit as st
from rag import corrective_rag

st.set_page_config(page_title="Corrective RAG", layout="centered")

st.title("🧠 Corrective RAG System")
st.write("Ask questions and get corrected, hallucination-reduced answers.")

question = st.text_input("Enter your question:")

if st.button("Get Answer"):
    if question.strip():
        with st.spinner("Thinking..."):
            answer = corrective_rag(question)
        st.success("Answer:")
        st.write(answer)
    else:
        st.warning("Please enter a question.")
