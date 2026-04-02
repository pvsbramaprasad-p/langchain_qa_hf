# utils.py
import os
from pathlib import Path
from typing import List

from langchain_ollama import OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredPowerPointLoader,
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

import config


# Map extension → loader class (must stay in sync with config.SUPPORTED_EXTENSIONS)
_LOADER_MAP = {
    ".txt":  TextLoader,
    ".pdf":  PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".pptx": UnstructuredPowerPointLoader,
}


# ---------------------------------------------------------------------------
# Document loading
# ---------------------------------------------------------------------------

def _load_single_file(file_path: Path) -> List[Document]:
    """Load one file using the correct loader for its extension.

    Returns a list of Document objects (some loaders like PyPDFLoader
    return one Document per page).
    """
    ext = file_path.suffix.lower()
    loader_cls = _LOADER_MAP.get(ext)

    if loader_cls is None:
        print(f"  [skip] unsupported type: {file_path.name}")
        return []

    try:
        loader = loader_cls(str(file_path))
        docs = loader.load()
        # Attach the source filename to every document's metadata
        for doc in docs:
            doc.metadata.setdefault("source", str(file_path))
            doc.metadata["file_type"] = ext.lstrip(".")
        return docs
    except Exception as e:
        print(f"  [error] could not load {file_path.name}: {e}")
        return []


def load_documents(path: str = config.DATA_DIR) -> List[Document]:
    """Recursively load all supported files from *path*.

    Supported formats: .txt, .pdf, .docx, .pptx

    Raises:
        FileNotFoundError: if the directory does not exist.
        ValueError: if no supported files are found.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Data directory not found: '{path}'. "
            "Create it and add documents before running."
        )

    supported_exts = set(_LOADER_MAP.keys())
    all_files = [
        p for p in Path(path).rglob("*")
        if p.is_file() and p.suffix.lower() in supported_exts
    ]

    if not all_files:
        raise ValueError(
            f"No supported files found in '{path}'. "
            f"Supported formats: {', '.join(sorted(supported_exts))}"
        )

    print(f"Found {len(all_files)} file(s) in '{path}':")
    all_docs: List[Document] = []
    counts: dict = {}

    for file_path in sorted(all_files):
        ext = file_path.suffix.lower()
        docs = _load_single_file(file_path)
        if docs:
            all_docs.extend(docs)
            counts[ext] = counts.get(ext, 0) + 1
            print(f"  + {file_path.name}  ({len(docs)} page/section(s))")

    if not all_docs:
        raise ValueError("All files failed to load. Check the errors above.")

    summary = ", ".join(f"{v} {k[1:]}" for k, v in sorted(counts.items()))
    print(f"\nLoaded {len(all_docs)} document section(s) from {summary} file(s).")
    return all_docs


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def split_documents(documents: List[Document],
                    chunk_size: int = config.CHUNK_SIZE,
                    chunk_overlap: int = config.CHUNK_OVERLAP) -> List[Document]:
    """Split documents into overlapping chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks "
          f"(size={chunk_size}, overlap={chunk_overlap})")
    return chunks


# ---------------------------------------------------------------------------
# Vector DB — build fresh or load existing
# ---------------------------------------------------------------------------

def _make_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)


def build_or_load_vector_db(documents: List[Document] = None,
                             persist_directory: str = config.DB_DIR) -> Chroma:
    """Return a Chroma vector store.

    * If *persist_directory* already contains a DB, load and return it.
    * Otherwise embed *documents* and persist the new DB.
    """
    embeddings = _make_embeddings()
    db_exists = (
        os.path.exists(persist_directory)
        and os.listdir(persist_directory)
    )

    if db_exists:
        print(f"Loading existing vector DB from '{persist_directory}' ...")
        return Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings,
        )

    if not documents:
        raise ValueError(
            "No existing DB found and no documents provided. "
            "Pass documents to build a fresh vector DB."
        )

    print(f"Building new vector DB in '{persist_directory}' ...")
    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory,
    )


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def create_ollama_llm(model_name: str = config.OLLAMA_MODEL) -> OllamaLLM:
    """Create a streaming Ollama LLM client."""
    return OllamaLLM(
        model=model_name,
        temperature=0.2,
        streaming=True,
    )


# ---------------------------------------------------------------------------
# QA chain
# ---------------------------------------------------------------------------

_PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using \
ONLY the provided context.
If the context does not contain enough information to answer, say:
"I don't have enough information in the provided documents to answer this."

Context:
{context}

Question:
{question}

Answer:"""


def create_qa_chain(llm, vectordb: Chroma, k: int = config.TOP_K):
    """Build and return a LangChain LCEL retrieval-QA chain."""
    retriever = vectordb.as_retriever(search_kwargs={"k": k})

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=_PROMPT_TEMPLATE,
    )

    chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
    )
    return chain