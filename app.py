# =========================
# AGRICULTURE RAG CHATBOT
# =========================

# ========= IMPORTS =========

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

import os


# ========= GEMINI API =========

os.environ["GOOGLE_API_KEY"] = "AIzaSyAjEaskvZvKiw9DcfgCFSS5pNM_CXmkV9o"


# ========= LOAD DOCUMENTS =========

from langchain_community.document_loaders import TextLoader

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

print(documents)

# ========= TEXT SPLITTING =========

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

print(f"Total Chunks: {len(chunks)}")


# ========= EMBEDDING MODEL =========

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)


# ========= VECTOR STORE =========

vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embedding_model
)

print("FAISS Vector Store Created")


# ========= RETRIEVER =========

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)


# ========= LLM =========

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0.4
)


# ========= PROMPT TEMPLATE =========

prompt = ChatPromptTemplate.from_template(
    """
You are an expert Agriculture AI Assistant.

Answer the question ONLY from the provided context.

If the answer is not available in context,
say:
"I could not find relevant agricultural information."

Context:
{context}

Question:
{question}

Answer:
"""
)


# ========= FORMAT DOCUMENTS =========

def format_docs(docs):

    return "\n\n".join(
        doc.page_content for doc in docs
    )


# ========= OUTPUT PARSER =========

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


# ========= CHAT LOOP =========

print("\n===== AGRICULTURE RAG CHATBOT =====")
print("Type 'exit' to quit\n")

while True:

    user_question = input("You: ")

    if user_question.lower() == "exit":
        break

    response = rag_chain.invoke(user_question)

    print("\nAI:")
    print(response)
    print("\n" + "="*50 + "\n")