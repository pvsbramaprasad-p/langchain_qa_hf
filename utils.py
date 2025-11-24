# utils.py
import os
from langchain_ollama import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough


def load_documents(path="./data"):
    loader = DirectoryLoader(path, glob="*.txt", loader_cls=TextLoader)
    return loader.load()


def split_documents(documents, chunk_size=800, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(documents)


def build_vector_db(documents, persist_directory="./db"):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    vectordb.persist()
    return vectordb


def create_ollama_llm(model_name="mistral:latest"):
    """
    Modern Ollama client (supports streaming)
    """
    return OllamaLLM(
        model=model_name,
        temperature=0.2,
        streaming=True     # allowed in new class
    )


def create_qa_chain(llm, vectordb, k=4):
    retriever = vectordb.as_retriever(search_kwargs={"k": k})

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
Answer the question strictly using the context.

Context:
{context}

Question:
{question}

Answer:
"""
    )

    chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )
    return chain
