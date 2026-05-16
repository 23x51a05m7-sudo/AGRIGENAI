# =========================================
# AGRICULTURE RAG CHATBOT
# PROFESSIONAL STREAMLIT VERSION
# =========================================

# ========= IMPORTS =========

import streamlit as st
import os

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import RunnablePassthrough


# ========= PAGE CONFIG =========

st.set_page_config(
    page_title="Agriculture AI",
    page_icon="🌱",
    layout="wide"
)


# ========= CUSTOM CSS =========

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.stChatMessage {
    border-radius: 15px;
    padding: 10px;
    margin-bottom: 10px;
}

h1 {
    color: #4CAF50;
    text-align: center;
}

.block-container {
    padding-top: 2rem;
}

</style>
""", unsafe_allow_html=True)


# ========= TITLE =========

st.title("🌱 Agriculture RAG Chatbot")

st.markdown("""
Ask questions about:
- Crops
- Fertilizers
- Irrigation
- Plant Diseases
- Farming Methods
""")


# ========= GEMINI API =========

os.environ["GOOGLE_API_KEY"] = "AIzaSyAjEaskvZvKiw9DcfgCFSS5pNM_CXmkV9o"


# =========================================
# LOAD VECTOR DATABASE ONLY ONCE
# =========================================
from langchain_community.document_loaders import TextLoader
@st.cache_resource

def load_vectorstore():

    # ===== LOAD DOCUMENTS =====

# Load File 1
    loader1 = TextLoader("data/farming.txt")
    docs1 = loader1.load()

    # Load File 2
    loader2 = TextLoader(
        "data/agriculture.txt",
        encoding="utf-8"
    )
    docs2 = loader2.load()

    # Combine Documents
    documents = docs1 + docs2



    # ===== TEXT SPLITTER =====

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(
        documents
    )


    # ===== EMBEDDING MODEL =====

    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )


    # ===== CREATE VECTOR STORE =====

    vectorstore = FAISS.from_documents(
        chunks,
        embedding_model
    )

    return vectorstore


# ========= LOAD VECTORSTORE =========

vectorstore = load_vectorstore()


# ========= RETRIEVER =========

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)


# ========= FAST GEMINI MODEL =========

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0.2
)


# ========= PROMPT =========

prompt = ChatPromptTemplate.from_template(
    """
You are an expert Agriculture AI Assistant.

Answer ONLY from the provided context.

If information is unavailable,
say:
"I could not find relevant agricultural information."

Context:
{context}

Question:
{question}

Answer:
"""
)


# ========= FORMAT DOCS =========

def format_docs(docs):

    return "\n\n".join(
        doc.page_content for doc in docs
    )


# ========= PARSER =========

parser = StrOutputParser()


# ========= LCEL RAG CHAIN =========

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | parser
)


# =========================================
# CHAT HISTORY
# =========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ========= DISPLAY CHAT =========

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# =========================================
# USER INPUT
# =========================================

user_question = st.chat_input(
    "Ask Agriculture Question..."
)


if user_question:

    # Store User Message
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    # Display User Message
    with st.chat_message("user"):

        st.markdown(user_question)


    # Generate AI Response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            response = rag_chain.invoke(
                user_question
            )

            st.markdown(response)

    # Store AI Response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })