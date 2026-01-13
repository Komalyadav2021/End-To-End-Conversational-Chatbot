import os
import streamlit as st
from dotenv import load_dotenv

# -------------------- LangChain Imports --------------------
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.document_loaders import PyPDFLoader
# (Later you can add DocxLoader, UnstructuredXMLLoader)

from langchain.chains import (
    create_history_aware_retriever,
    create_retrieval_chain
)
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory

# -------------------- CONFIG --------------------
load_dotenv()

CHROMA_DIR = "chroma_db"
os.makedirs(CHROMA_DIR, exist_ok=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# -------------------- STREAMLIT UI --------------------
st.set_page_config(page_title="📄 RAG Document Q&A", layout="wide")
st.title("📄 Conversational RAG with Documents")

if not GROQ_API_KEY:
    st.error("❌ GROQ_API_KEY not found. Please set it in the .env file.")
    st.stop()

# -------------------- LLM --------------------
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="meta-llama/llama-4-maverick-17b-128e-instruct"
)

# -------------------- EMBEDDINGS --------------------
# ⚠️ Lighter model to avoid memory/page-file crash on Windows
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------- SESSION STATE --------------------
if "store" not in st.session_state:
    st.session_state.store = {}

if "retriever" not in st.session_state:
    st.session_state.retriever = None

# -------------------- FILE UPLOAD --------------------
uploaded_files = st.file_uploader(
    "📤 Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

# -------------------- VECTORSTORE --------------------
import shutil

def create_or_load_vectorstore(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=250,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    splits = splitter.split_documents(documents)

    try:
        vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings
        )
        vectorstore.add_documents(splits)
    except Exception:
        # Handles dimension mismatch / corrupted DB
        shutil.rmtree(CHROMA_DIR, ignore_errors=True)
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory=CHROMA_DIR
        )

    return vectorstore


# -------------------- DOCUMENT INGESTION --------------------
if uploaded_files and st.session_state.retriever is None:
    with st.spinner("🔄 Processing documents..."):
        documents = []

        for file in uploaded_files:
            temp_path = f"temp_{file.name}"
            with open(temp_path, "wb") as f:
                f.write(file.getvalue())

            loader = PyPDFLoader(temp_path)
            documents.extend(loader.load())

            os.remove(temp_path)

        vectorstore = create_or_load_vectorstore(documents)
        st.session_state.retriever = vectorstore.as_retriever(
            search_kwargs={"k": 6}
        )

    st.success("✅ Documents indexed successfully")

# -------------------- RAG CHAIN --------------------
if st.session_state.retriever:

    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            ("system",
             "Given the chat history and the latest user question, "
             "rewrite the question as a standalone question."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ]
    )

    history_aware_retriever = create_history_aware_retriever(
        llm,
        st.session_state.retriever,
        contextualize_prompt
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system",
             "Answer the question using only the provided context. "
             "If the answer is clearly implied by the paper’s introduction or abstract, you may summarize it."
             "If the answer is not in the context, say you don't know.\n\n{context}"),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ]
    )

    qa_chain = create_stuff_documents_chain(llm, qa_prompt)

    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        qa_chain
    )

    def get_session_history(session_id: str) -> BaseChatMessageHistory:
        if session_id not in st.session_state.store:
            st.session_state.store[session_id] = ChatMessageHistory()
        return st.session_state.store[session_id]

    session_id = st.text_input("🆔 Session ID", value="default")

    conversational_rag = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )

    user_input = st.text_input("❓ Ask a question about the documents")

    if user_input:
        with st.spinner("🤖 Thinking..."):
            response = conversational_rag.invoke(
                {"input": user_input},
                config={"configurable": {"session_id": session_id}}
            )

        st.markdown("### ✅ Answer")
        st.write(response["answer"])

else:
    st.info("📌 Upload documents to start chatting.")

