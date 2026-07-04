import os
import requests
import psycopg
import streamlit as st
from pypdf import PdfReader
from dotenv import load_dotenv
from psycopg.rows import dict_row

load_dotenv()

SUPABASE_DB_URL = os.getenv("SUPABASE_DB_URL")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2")
EMBED_MODEL = os.getenv("EMBED_MODEL", "embeddinggemma")

EMBED_DIMENSIONS = 768


def get_connection():
    if not SUPABASE_DB_URL:
        raise ValueError("SUPABASE_DB_URL is missing. Add it to your .env file.")

    return psycopg.connect(
        SUPABASE_DB_URL,
        row_factory=dict_row
    )


def vector_to_sql(vector):
    return "[" + ",".join(str(x) for x in vector) + "]"


def create_embedding(text):
    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": text,
            "dimensions": EMBED_DIMENSIONS
        },
        timeout=120
    )

    response.raise_for_status()
    data = response.json()

    return data["embeddings"][0]


def ask_llama(question, context):
    prompt = f"""
You are a helpful RAG assistant.

Answer the user's question using ONLY the context below.
If the answer is not in the context, say:
"I could not find that in the uploaded PDFs."

Context:
{context}

Question:
{question}
"""

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": "You answer questions using only the provided document context."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False
        },
        timeout=300
    )

    response.raise_for_status()
    data = response.json()

    return data["message"]["content"]


def chunk_text(text, max_chars=1200, overlap=200):
    text = " ".join(text.split())

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + max_chars, len(text))
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - overlap

    return chunks


def save_chunk(file_name, page_number, chunk_index, content, embedding):
    embedding_sql = vector_to_sql(embedding)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                insert into rag_documents
                (file_name, page_number, chunk_index, content, embedding)
                values (%s, %s, %s, %s, %s::vector)
                """,
                (
                    file_name,
                    page_number,
                    chunk_index,
                    content,
                    embedding_sql
                )
            )


def search_documents(question, match_count=5):
    question_embedding = create_embedding(question)
    question_embedding_sql = vector_to_sql(question_embedding)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                select *
                from match_rag_documents(%s::vector, %s)
                """,
                (
                    question_embedding_sql,
                    match_count
                )
            )

            return cur.fetchall()


def clear_database():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("delete from rag_documents")


st.set_page_config(
    page_title="PDF RAG with Llama + Supabase",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF RAG App using Llama + Supabase SQL Database")

st.write(
    "Upload PDFs, store them in Supabase as vector embeddings, "
    "and ask questions using Llama."
)

tab1, tab2, tab3 = st.tabs(["Upload PDFs", "Ask Questions", "Database Tools"])


with tab1:
    st.header("Upload PDFs")

    uploaded_files = st.file_uploader(
        "Choose one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process and Save PDFs"):
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            total_chunks = 0

            for uploaded_file in uploaded_files:
                st.write(f"Processing: {uploaded_file.name}")

                reader = PdfReader(uploaded_file)

                for page_number, page in enumerate(reader.pages, start=1):
                    page_text = page.extract_text() or ""
                    chunks = chunk_text(page_text)

                    for chunk_index, chunk in enumerate(chunks):
                        embedding = create_embedding(chunk)

                        save_chunk(
                            file_name=uploaded_file.name,
                            page_number=page_number,
                            chunk_index=chunk_index,
                            content=chunk,
                            embedding=embedding
                        )

                        total_chunks += 1

            st.success(f"Done. Saved {total_chunks} chunks to Supabase.")


with tab2:
    st.header("Ask Questions")

    question = st.text_input("Ask something from your uploaded PDFs")

    match_count = st.slider(
        "Number of chunks to retrieve",
        min_value=1,
        max_value=10,
        value=5
    )

    if st.button("Ask Llama"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching Supabase and asking Llama..."):
                matches = search_documents(question, match_count)

                if not matches:
                    st.warning("No matching PDF chunks found.")
                else:
                    context_parts = []

                    for match in matches:
                        source = (
                            f"Source: {match['file_name']}, "
                            f"Page: {match['page_number']}, "
                            f"Similarity: {round(match['similarity'], 3)}"
                        )

                        context_parts.append(source + "\n" + match["content"])

                    context = "\n\n---\n\n".join(context_parts)

                    answer = ask_llama(question, context)

                    st.subheader("Answer")
                    st.write(answer)

                    st.subheader("Sources Used")
                    for match in matches:
                        st.markdown(
                            f"""
                            **File:** {match['file_name']}  
                            **Page:** {match['page_number']}  
                            **Similarity:** {round(match['similarity'], 3)}
                            """
                        )
                        with st.expander("View chunk"):
                            st.write(match["content"])


with tab3:
    st.header("Database Tools")

    st.warning("Use this only if you want to delete all uploaded PDF chunks.")

    if st.button("Clear Supabase RAG Database"):
        clear_database()
        st.success("Database cleared.")