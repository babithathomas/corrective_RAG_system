from langchain_community.llms import Ollama
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


llm = Ollama(model="llama3")


# -----------------------------
# 2. Load Documents
# -----------------------------
with open("documents/sample.txt", "r") as f:
    text = f.read()

docs = [Document(page_content=text)]

# -----------------------------
# 3. Split Documents
# -----------------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# -----------------------------
# 4. Create Vector Store
# -----------------------------
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# -----------------------------
# 5. Relevance Grading (CORE OF CRAG)
# -----------------------------
def grade_document(doc, question):
    prompt = f"""
    Question: {question}
    Document: {doc}

    Is this document relevant to the question?
    Answer only YES or NO.
    """
    result = llm.invoke(prompt)
    return "YES" in result.upper()

# -----------------------------
# 6. Query Rewriting
# -----------------------------
def rewrite_question(question):
    prompt = f"""
    Rewrite this question to improve document retrieval:
    {question}
    """
    return llm.invoke(prompt)

# -----------------------------
# 7. Final Answer Generation
# -----------------------------
def generate_answer(question, documents):
    context = "\n\n".join(d.page_content for d in documents)
    prompt = f"""
    Use the following context to answer the question.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    return llm.invoke(prompt)

# -----------------------------
# 8. Corrective RAG Pipeline
# -----------------------------
def corrective_rag(question):
    docs = retriever.invoke(question)

    relevant_docs = []
    needs_correction = False

    for d in docs:
        if grade_document(d.page_content, question):
            relevant_docs.append(d)
        else:
            needs_correction = True

    if needs_correction or not relevant_docs:
        print("⚠️ Low relevance detected. Rewriting query...")
        question = rewrite_question(question)
        docs = retriever.invoke(question)

        relevant_docs = docs

    answer = generate_answer(question, relevant_docs)
    return answer

# -----------------------------
# 9. Run
# -----------------------------
if __name__ == "__main__":
    print("🟢 Corrective RAG is running.")
    print("Type 'exit' to quit.\n")

    while True:
        user_question = input("🟢 Ask a question: ").strip()

        if user_question.lower() in ["exit", "quit"]:
            print("👋 Exiting Corrective RAG.")
            break

        response = corrective_rag(user_question)
        print("\n✅ Final Answer:\n", response)
        print("\n" + "-" * 50 + "\n")

