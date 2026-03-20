from langchain_groq import ChatGroq
from config import GROQ_API_KEY


def create_rag_chain(vector_db):

    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.1-8b-instant",
        temperature=0
    )

    retriever = vector_db.as_retriever()

    def rag_pipeline(query):

        docs = retriever.invoke(query)

        context = "\n".join([doc.page_content for doc in docs])

        prompt = f"""
You are an academic assistant.

Use ONLY the syllabus context below.

Syllabus Context:
{context}

Question:
{query}

Rules:
- Do not invent information
- Use only syllabus content
"""

        response = llm.invoke(prompt)

        return response.content

    return rag_pipeline