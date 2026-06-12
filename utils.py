# =============================================================================
# utils.py
# Full pipeline:
#   document loading - video transcription - image description - chunking - embedding - vector store - QA chain
#
# LLM: Poolside Malibu for both chat and vision.
# Supported file types: .txt  .pdf  .docx  .pptx
# =============================================================================

import os
import io
import zipfile
import shutil
import base64
from pathlib import Path
from typing import List

import httpx
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredPowerPointLoader,
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

import config

# ---------------------------------------------------------------------------
# File-type registries
# ---------------------------------------------------------------------------
_LOADER_MAP = {
    ".txt":  TextLoader,
    ".pdf":  PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".pptx": UnstructuredPowerPointLoader,
}

_PPTX_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".wmv", ".m4v", ".mkv"}
_PPTX_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".webp"}


# =============================================================================
# Poolside client helpers
# =============================================================================

def _poolside_base_url() -> str:
    return config.POOLSIDE_BASE_URL.rstrip("/") + "/openai/v1"


def _assert_api_key() -> None:
    if not config.POOLSIDE_API_KEY:
        raise EnvironmentError(
            "POOLSIDE_API_KEY is not set.\n"
            "  export POOLSIDE_API_KEY=ps-xxxxx"
        )


def _poolside_auth_headers() -> dict:
    """Return the explicit Bearer auth header Poolside expects.
    """
    return {"Authorization": f"Bearer {config.POOLSIDE_API_KEY}"}


def _poolside_http_client() -> httpx.Client:
    """Return an httpx client with SSL verification disabled.
    """
    return httpx.Client(verify=config.POOLSIDE_SSL_VERIFY)


def _poolside_async_http_client() -> httpx.AsyncClient:
    """Async variant — required by the streaming FastAPI endpoint (astream)."""
    return httpx.AsyncClient(verify=config.POOLSIDE_SSL_VERIFY)


# =============================================================================
# LLM — Poolside Malibu (chat)
# =============================================================================

def create_llm() -> ChatOpenAI:
    """Return a streaming Poolside Malibu LLM for the QA chain.

    Auth  : explicit Bearer header via default_headers.
    SSL   : controlled by POOLSIDE_SSL_VERIFY (False = skip cert check).
    httpx : both sync and async clients are passed so streaming works in both
            the CLI (sync .stream()) and FastAPI (async .astream()).
    """
    _assert_api_key()
    print(f"LLM : Poolside Malibu  ({config.POOLSIDE_BASE_URL})")
    if not config.POOLSIDE_SSL_VERIFY:
        print("      SSL verification disabled (POOLSIDE_SSL_VERIFY=false)")
    return ChatOpenAI(
        model=config.POOLSIDE_MODEL,
        openai_api_key="poolside",              # dummy — auth is in default_headers
        openai_api_base=_poolside_base_url(),
        default_headers=_poolside_auth_headers(),
        temperature=0.2,
        streaming=True,
        http_client=_poolside_http_client(),
        http_async_client=_poolside_async_http_client(),
    )

# =============================================================================
# Image processing — shared helper
# =============================================================================

# Maximum dimension (px) before we resize an image before sending to vision LLM.
# Keeps requests well under typical gateway body-size limits (~1 MB encoded).
_IMAGE_MAX_DIM = 1024


def _resize_image_bytes(image_bytes: bytes, max_dim: int = _IMAGE_MAX_DIM) -> tuple[bytes, str]:
    """Resize an image so its longest edge is ≤ max_dim, return (bytes, ext).

    Always re-encodes as JPEG (for compression and universally supported).
    If the image is already small enough it is re-encoded as JPEG anyway
    so the caller gets a consistent format.
    """
    from PIL import Image as PILImage
    img = PILImage.open(io.BytesIO(image_bytes)).convert("RGB")
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), PILImage.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue(), "jpeg"


def _describe_image(image_bytes: bytes, image_name: str, source_label: str) -> str:
    """Convert raw image bytes → descriptive text.

    Routes to the backend set by IMAGE_BACKEND in config:
      "vision_llm" — Poolside Malibu vision API -- for now our enterprise poolside does not support this.
      "ocr"        — Tesseract, text-in-image only
      "skip"       — returns "" immediately

    Returns "" for decorative images to safely skip them.
    """
    backend = config.IMAGE_BACKEND.lower()

    if backend == "skip":
        return ""

    # ── Tesseract OCR ────────────────────────────────────────────────────────
    if backend == "ocr":
        try:
            import pytesseract
            from PIL import Image as PILImage
            img  = PILImage.open(io.BytesIO(image_bytes))
            text = pytesseract.image_to_string(img).strip()
            return text
        except ImportError:
            print("  [skip image] Install: pip install pytesseract Pillow  "
                  "+ system tesseract binary")
            return ""
        except Exception as exc:
            print(f"  [ocr error] {image_name}: {exc}")
            return ""

    # ── Poolside Malibu vision ───────────────────────────────────────────────
    if backend == "vision_llm":
        _assert_api_key()
        try:
            from openai import OpenAI

            # Resize first to avoid 413 Request Entity Too Large
            try:
                image_bytes, media_type = _resize_image_bytes(image_bytes)
            except Exception:
                # Pillow not available or corrupt image — fall back to raw bytes
                ext        = Path(image_name).suffix.lower().lstrip(".")
                media_type = "jpeg" if ext in ("jpg", "jpeg") else (ext or "png")

            b64 = base64.b64encode(image_bytes).decode("utf-8")

            client = OpenAI(
                api_key="poolside",
                base_url=_poolside_base_url(),
                default_headers=_poolside_auth_headers(),
                http_client=_poolside_http_client(),
            )

            response = client.chat.completions.create(
                model=config.VISION_MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type":       "base64",
                                "media_type": f"image/{media_type}",
                                "data":       b64,
                            },
                        },
                        {
                            "type": "text",
                            "text": (
                                "This image is from a business document. "
                                "Describe all visible text, data values, and meaningful content. "
                                "For charts or diagrams, explain what they show and include key figures. "
                                "If the image is purely decorative (logo, background, icon) "
                                "with no informational content, respond with exactly: decorative only"
                            ),
                        },
                    ],
                }],
                max_tokens=512,
            )
            description = response.choices[0].message.content.strip()
            return "" if description.lower() == "decorative only" else description

        except Exception as exc:
            print(f"  [vision error] {image_name} from {source_label}: {exc}")
            return ""

    print(f"  [config error] Unknown IMAGE_BACKEND '{backend}'. "
          "Use 'vision_llm', 'ocr', or 'skip'.")
    return ""

# =============================================================================
# PPTX — video transcription (Whisper)
# =============================================================================

def _transcribe_pptx_videos(pptx_path: Path) -> List[Document]:
    """Extract and transcribe video files embedded inside a .pptx archive.

    A .pptx is a ZIP; videos live at ppt/media/*.mp4 etc.
    Returns one Document per video with a non-empty transcript.
    Returns [] silently if Whisper is not installed or no videos exist.
    """
    try:
        import whisper
    except ImportError:
        print("  [skip video] Install: pip install openai-whisper  "
              "+ system ffmpeg binary")
        return []

    docs = []
    try:
        with zipfile.ZipFile(str(pptx_path), "r") as z:
            video_entries = [
                f for f in z.namelist()
                if f.startswith("ppt/media/")
                and Path(f).suffix.lower() in _PPTX_VIDEO_EXTENSIONS
            ]

        if not video_entries:
            return []

        print(f"  [video] {len(video_entries)} video(s) in {pptx_path.name} — transcribing ...")
        model = whisper.load_model(config.WHISPER_MODEL)
        media_dir = pptx_path.parent / f".media_{pptx_path.stem}"
        media_dir.mkdir(exist_ok=True)

        try:
            # ── Pass 1: extract all videos to disk fully ──────────────────────
            extracted: list[tuple[str, Path]] = []
            with zipfile.ZipFile(str(pptx_path), "r") as z:
                for entry in video_entries:
                    video_name = Path(entry).name
                    video_path = media_dir / video_name

                    with z.open(entry) as src, open(video_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    dst_stat = video_path.stat() if video_path.exists() else None

                    if dst_stat and dst_stat.st_size > 0:
                        extracted.append((video_name, video_path))
                        print(f"    extracted {video_name} "
                              f"({dst_stat.st_size:,} bytes) → {video_path}")
                    else:
                        print(f"    [error] {video_name}: file empty or missing after extraction")

            # ── Pass 2: transcribe each confirmed file ────────────────────────
            for video_name, video_path in extracted:
                try:
                    print(f"    transcribing {video_path} ...")
                    result     = model.transcribe(str(video_path))
                    transcript = result["text"].strip()
                    if transcript:
                        # Prefix the transcript with context so the retriever
                        # knows this is video content and can surface it on
                        # queries like "summarise the video" or "what was said".
                        prefixed = (
                            f"[Video transcript from {pptx_path.name} — {video_name}]\n\n"
                            f"{transcript}"
                        )
                        docs.append(Document(
                            page_content=prefixed,
                            metadata={
                                "source":       str(pptx_path),
                                "file_type":    "pptx_video",
                                "video_file":   video_name,
                                "content_type": "video_transcript",
                                "pptx_name":    pptx_path.name,
                            },
                        ))
                        print(f"    + transcribed {video_name} "
                              f"({len(transcript)} chars)")
                    else:
                        print(f"    [empty transcript] {video_name}")
                except Exception as exc:
                    print(f"    [error transcribing {video_name}]: {exc}")

        finally:
            # Always clean up the extracted video files
            for _, video_path in extracted:
                try:
                    video_path.unlink(missing_ok=True)
                except Exception:
                    pass
            try:
                media_dir.rmdir()   # only removes if empty
            except Exception:
                pass

    except Exception as exc:
        print(f"  [error opening pptx for video]: {exc}")

    return docs

# =============================================================================
# PPTX — image extraction
# =============================================================================

def _extract_images_from_pptx(pptx_path: Path) -> List[Document]:
    """Extract and describe images embedded in a .pptx archive.

    Images live at ppt/media/ inside the ZIP.
    Images smaller than IMAGE_MIN_SIZE in either dimension are skipped.
    """
    if config.IMAGE_BACKEND == "skip":
        return []

    try:
        from PIL import Image as PILImage
    except ImportError:
        print("  [skip pptx images] Install: pip install Pillow")
        return []

    docs = []
    try:
        with zipfile.ZipFile(str(pptx_path), "r") as z:
            image_entries = [
                f for f in z.namelist()
                if f.startswith("ppt/media/")
                and Path(f).suffix.lower() in _PPTX_IMAGE_EXTENSIONS
            ]

        if not image_entries:
            return []

        print(f"  [images] {len(image_entries)} image(s) in {pptx_path.name}")

        with zipfile.ZipFile(str(pptx_path), "r") as z:
            for entry in image_entries:
                image_name  = Path(entry).name
                image_bytes = z.read(entry)

                try:
                    img           = PILImage.open(io.BytesIO(image_bytes))
                    width, height = img.size
                except Exception:
                    continue

                if width < config.IMAGE_MIN_SIZE or height < config.IMAGE_MIN_SIZE:
                    continue

                description = _describe_image(image_bytes, image_name, pptx_path.name)
                if description:
                    prefixed = (
                        f"[Image extracted from {pptx_path.name} — {image_name} "
                        f"({width}x{height}px)]\n\n{description}"
                    )
                    docs.append(Document(
                        page_content=prefixed,
                        metadata={
                            "source":       str(pptx_path),
                            "file_type":    "pptx_image",
                            "content_type": "image_description",
                            "image_name":   image_name,
                            "pptx_name":    pptx_path.name,
                            "width":        width,
                            "height":       height,
                        },
                    ))
                    print(f"    + described {image_name} "
                          f"({width}x{height}px, {len(description)} chars)")

    except Exception as exc:
        print(f"  [error extracting pptx images from {pptx_path.name}]: {exc}")

    return docs


# =============================================================================
# PDF — image extraction
# =============================================================================

def _extract_images_from_pdf(pdf_path: Path) -> List[Document]:
    """Extract and describe images embedded in a PDF using PyMuPDF.

    PyMuPDF (fitz) gives direct access to raw image bytes per page, preserving
    original quality without having to render entire pages.
    Images smaller than IMAGE_MIN_SIZE in either dimension are skipped.
    """
    if config.IMAGE_BACKEND == "skip":
        return []

    try:
        import fitz 
    except ImportError:
        print("  [skip pdf images] Install: pip install pymupdf")
        return []

    docs = []
    try:
        pdf = fitz.open(str(pdf_path))
        for page_num, page in enumerate(pdf, start=1):
            for img_index, img_ref in enumerate(page.get_images(full=True)):
                xref       = img_ref[0]
                base_image = pdf.extract_image(xref)
                width      = base_image["width"]
                height     = base_image["height"]

                if width < config.IMAGE_MIN_SIZE or height < config.IMAGE_MIN_SIZE:
                    continue

                image_bytes = base_image["image"]
                image_ext   = base_image["ext"]
                image_name  = f"page{page_num}_img{img_index}.{image_ext}"

                description = _describe_image(image_bytes, image_name, pdf_path.name)
                if description:
                    prefixed = (
                        f"[Image extracted from {pdf_path.name} — page {page_num}, "
                        f"{image_name} ({width}x{height}px)]\n\n{description}"
                    )
                    docs.append(Document(
                        page_content=prefixed,
                        metadata={
                            "source":       str(pdf_path),
                            "file_type":    "pdf_image",
                            "content_type": "image_description",
                            "page_number":  page_num,
                            "image_name":   image_name,
                            "pdf_name":     pdf_path.name,
                            "width":        width,
                            "height":       height,
                        },
                    ))
                    print(f"    + described {image_name} "
                          f"({width}x{height}px, {len(description)} chars)")
        pdf.close()
    except Exception as exc:
        print(f"  [error extracting pdf images from {pdf_path.name}]: {exc}")

    return docs

# =============================================================================
# Document loading — orchestration
# =============================================================================

def _load_single_file(file_path: Path) -> List[Document]:
    """Load one file and return all Documents including media extractions.

    .pptx  → slide text  + video transcripts  + image descriptions
    .pdf   → page text   + image descriptions
    .docx  → body text
    .txt   → plain text

    Per-file errors are caught and printed; an empty list is returned so one
    bad file never aborts the entire ingestion run.
    """
    ext        = file_path.suffix.lower()
    loader_cls = _LOADER_MAP.get(ext)

    if loader_cls is None:
        print(f"  [skip] unsupported format: {file_path.name}")
        return []

    try:
        docs = loader_cls(str(file_path)).load()

        # Tag every document with its source and file type
        for doc in docs:
            doc.metadata.setdefault("source", str(file_path))
            doc.metadata["file_type"] = ext.lstrip(".")

        # Augment PPTX with video transcripts and image descriptions
        if ext == ".pptx":
            docs += _transcribe_pptx_videos(file_path)
            docs += _extract_images_from_pptx(file_path)

        # Augment PDF with image descriptions
        if ext == ".pdf":
            docs += _extract_images_from_pdf(file_path)

        return docs

    except Exception as exc:
        print(f"  [error loading {file_path.name}]: {exc}")
        return []


def load_documents(path: str = config.DATA_DIR) -> List[Document]:
    """Recursively load all supported files from *path*.

    Supported formats: .txt  .pdf  .docx  .pptx

    Raises:
        FileNotFoundError — directory does not exist.
        ValueError        — no supported files found, or all files failed.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Data directory not found: '{path}'. "
            "Create it and add documents before running."
        )

    supported = set(_LOADER_MAP.keys())
    all_files = [
        p for p in Path(path).rglob("*")
        if p.is_file() and p.suffix.lower() in supported
    ]

    if not all_files:
        raise ValueError(
            f"No supported files found in '{path}'. "
            f"Supported formats: {', '.join(sorted(supported))}"
        )

    print(f"Found {len(all_files)} file(s) in '{path}':")
    all_docs: List[Document] = []
    counts:   dict           = {}

    for fp in sorted(all_files):
        docs = _load_single_file(fp)
        if docs:
            all_docs.extend(docs)
            counts[fp.suffix.lower()] = counts.get(fp.suffix.lower(), 0) + 1
            print(f"  + {fp.name}  ({len(docs)} section(s))")

    if not all_docs:
        raise ValueError("All files failed to load. Check errors above.")

    summary = ", ".join(f"{v} {k[1:]}" for k, v in sorted(counts.items()))
    print(f"\nLoaded {len(all_docs)} total section(s) from {summary} file(s).")
    return all_docs


# =============================================================================
# Chunking
# =============================================================================

def split_documents(
    documents:     List[Document],
    chunk_size:    int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> List[Document]:
    """Split documents into overlapping chunks ready for embedding.

    Uses RecursiveCharacterTextSplitter which tries to split on natural
    boundaries (paragraphs → sentences → words) before falling back to
    raw character splits, keeping sentences intact wherever possible.
    """
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    ).split_documents(documents)
    print(f"Split into {len(chunks)} chunks "
          f"(size={chunk_size}, overlap={chunk_overlap})")
    return chunks

# =============================================================================
# Embeddings
# =============================================================================

def _make_embeddings() -> HuggingFaceEmbeddings:
    """Local HuggingFace embedding model — no API call required."""
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)


# =============================================================================
# Vector store factory
# =============================================================================

def build_or_load_vector_db(documents: List[Document] = None) -> VectorStore:
    """Return the configured vector store (Chroma).

    - Existing store → loaded and returned immediately (no re-embedding).
    - New store + documents provided → indexed and persisted.
    - New store + no documents → raises ValueError.
    """
    return _chroma_store(documents)


def _chroma_store(documents: List[Document] = None) -> VectorStore:
    """Local ChromaDB — for development and single-node deployments."""
    try:
        from langchain_community.vectorstores import Chroma
    except ImportError:
        raise ImportError("Run: pip install chromadb")

    embeddings = _make_embeddings()
    db_exists  = os.path.exists(config.DB_DIR) and os.listdir(config.DB_DIR)

    if db_exists:
        print(f"Loading existing ChromaDB from '{config.DB_DIR}' ...")
        return Chroma(
            persist_directory=config.DB_DIR,
            embedding_function=embeddings,
        )

    if not documents:
        raise ValueError(
            f"No ChromaDB found at '{config.DB_DIR}' and no documents provided."
        )

    print(f"Building ChromaDB in '{config.DB_DIR}' ...")
    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=config.DB_DIR,
    )

# =============================================================================
# QA chain — with conversation memory
# =============================================================================
#
# Why two prompts?
#
# A memory implementation would concatenate the full conversation history
# into the retriever's search query.  This degrades retrieval because the
# embedding of a long multi-turn conversation is a much weaker search signal
# than a clean, focused question.
#
# The correct pattern (LangChain's "history-aware retriever") uses a two-step
# approach:
#
#   Step 1 — Condense
#     history + new question  →  Malibu  →  standalone rephrased question
#     e.g. "What about for digital engineering products?" + prior SSO context
#          → "What is the SSO strategy for digital products?"
#
#   Step 2 — Retrieve + Answer  (identical to the non-memory chain)
#     rephrased question  →  retriever  →  filled prompt  →  Malibu  →  answer
#
# The retriever always sees a clean, standalone question regardless of how
# long the conversation has grown.  This keeps retrieval quality high.
#
# Memory is STATELESS on the server — the caller owns the history.
# Every request passes the full conversation history in; the server returns
# the new answer.  The client (React / CLI) appends it to their local list
# and sends the updated history on the next turn.

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun


# ── Prompt 1: condense history + new question → standalone question ──────────
_CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Given a conversation history and a follow-up question, rephrase the "
     "follow-up into a standalone question that contains all context needed "
     "to search a document database — without needing the conversation history. "
     "IMPORTANT: If the question mentions video, transcript, image, or screenshot, "
     "preserve those words exactly in the rephrased question. "
     "If the question is already standalone, return it unchanged."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# ── Prompt 2: answer from retrieved context ───────────────────────────────────
_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. "
     "Answer the question using ONLY the information in the context below. "
     "The context may include slide text, video transcripts (labelled "
     "[Video transcript from ...]), and image OCR text (labelled "
     "[Image extracted from ...]). Use all of it.\n"
     "If the context does not contain sufficient information, respond with:\n"
     "\"I don't have enough information in the provided documents to answer this.\"\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# Keywords that signal the user is asking about a specific content type.
# When detected, we add a metadata-filtered retrieval pass on top of
# the standard semantic search so the relevant chunks are guaranteed
# to appear in the context window.
_VIDEO_KEYWORDS = {"video", "transcript", "said", "spoken", "narrat", "audio", "recording"}
_IMAGE_KEYWORDS = {"image", "picture", "photo", "screenshot", "diagram", "chart", "ocr", "figure"}


# =============================================================================
# Custom retriever wrapper (optional metadata filtering hook)
# =============================================================================
class MultiModalKeywordRetriever(BaseRetriever):
    """
    Wraps a base retriever and optionally applies metadata filters
    for video/image-related queries before semantic search.
    """

    def __init__(self, base_retriever: BaseRetriever):
        super().__init__()
        self.base_retriever = base_retriever

    def _run(self, query: str, run_manager: CallbackManagerForRetrieverRun):
        q = query.lower()

        # Detect modality hints
        if any(k in q for k in _VIDEO_KEYWORDS):
            # You can extend this to real vectorstore filters if supported
            docs = self.base_retriever.get_relevant_documents(
                query,
                metadata_filter={"type": "video"}
            )
            if docs:
                return docs

        if any(k in q for k in _IMAGE_KEYWORDS):
            docs = self.base_retriever.get_relevant_documents(
                query,
                metadata_filter={"type": "image"}
            )
            if docs:
                return docs

        # fallback: normal retrieval
        return self.base_retriever.get_relevant_documents(query)


# =============================================================================
# Chain builder
# =============================================================================
def build_qa_chain(llm, retriever: BaseRetriever):
    """
    Creates a full history-aware RAG chain.
    """

    # Wrap retriever with memory-aware logic
    wrapped_retriever = MultiModalKeywordRetriever(retriever)

    # Step 1: history-aware retriever
    history_aware_retriever = create_history_aware_retriever(
        llm=llm,
        retriever=wrapped_retriever,
        prompt=_CONDENSE_PROMPT,
    )

    # Step 2: document QA chain
    doc_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=_ANSWER_PROMPT,
    )

    # Step 3: full retrieval QA chain
    qa_chain = create_retrieval_chain(
        history_aware_retriever,
        doc_chain
    )

    return qa_chain


# =============================================================================
# Example usage (do NOT include in production if not needed)
# =============================================================================
if __name__ == "__main__":
    """
    Example wiring (pseudo-code — replace with your actual LLM + vectorstore).
    """

    from langchain_openai import ChatOpenAI
    from langchain_community.vectorstores import FAISS
    from langchain_openai import OpenAIEmbeddings

    # --- Example LLM ---
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # --- Example vector store ---
    vectorstore = FAISS.load_local(
        "my_index",
        OpenAIEmbeddings(),
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    # --- Build chain ---
    qa_chain = build_qa_chain(llm, retriever)

    # --- Conversation history (client-managed) ---
    chat_history = [
        HumanMessage(content="What is SSO?"),
        AIMessage(content="SSO stands for Single Sign-On...")
    ]

    # --- Ask question ---
    response = qa_chain.invoke({
        "input": "How does it apply to mobile apps?",
        "chat_history": chat_history
    })

    print(response["answer"])


    def _detect_media_intent(text: str) -> tuple[bool, bool]:
    """Return (wants_video, wants_image) based on keywords in the text."""
    lower = text.lower()
    wants_video = any(kw in lower for kw in _VIDEO_KEYWORDS)
    wants_image = any(kw in lower for kw in _IMAGE_KEYWORDS)
    return wants_video, wants_image


class _MediaAwareRetriever(BaseRetriever):
    """A retriever that combines semantic search with metadata-filtered retrieval.

    For queries that mention video/transcript/image, it:
      1. Runs a standard semantic search (top-k results).
      2. Runs a metadata-filtered search that forces video or image chunks
         into the results regardless of semantic similarity score.
      3. Deduplicates and returns the union.

    This solves the core problem: video transcript embeddings are dominated
    by speech content, not by the word "video", so a user asking
    "summarise the video transcript" gets near-zero similarity against the
    transcript chunks in a pure semantic search.
    """

    vectordb: VectorStore
    k: int = 4
    media_k: int = 3   # extra chunks fetched from metadata-filtered search

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:

        wants_video, wants_image = _detect_media_intent(query)

        # ── Standard semantic search ─────────────────────────────────────────
        semantic_docs = self.vectordb.similarity_search(query, k=self.k)
        seen_ids = {id(d) for d in semantic_docs}
        results = list(semantic_docs)

        # ── Metadata-filtered top-up for video queries ───────────────────────
        if wants_video:
            try:
                video_docs = self.vectordb.similarity_search(
                    query,
                    k=self.media_k,
                    filter={"file_type": "pptx_video"},
                )
                for doc in video_docs:
                    if id(doc) not in seen_ids:
                        results.append(doc)
                        seen_ids.add(id(doc))
            except Exception:
                # Some vector store backends don't support metadata filtering;
                # fall back to semantic-only gracefully.
                pass

        # ── Metadata-filtered top-up for image queries ───────────────────────
        if wants_image:
            for img_type in ("pptx_image", "pdf_image"):
                try:
                    img_docs = self.vectordb.similarity_search(
                        query,
                        k=self.media_k,
                        filter={"file_type": img_type},
                    )
                    for doc in img_docs:
                        if id(doc) not in seen_ids:
                            results.append(doc)
                            seen_ids.add(id(doc))
                except Exception:
                    pass

        return results


def create_qa_chain(
    llm: ChatOpenAI,
    vectordb: VectorStore,
    k: int = config.TOP_K
):
    """Build a memory-enabled RAG chain with a media-aware retriever.

    The chain accepts:
      input       : str                  — the user's latest question
      chat_history: list[BaseMessage]    — all prior turns (may be empty)

    Returns a dict:
      answer      : str                  — the LLM's response
      context     : list[Document]       — retrieved chunks (for debugging)

    Flow:
      1. history + input  →  Malibu  →  standalone rephrased question
                             (media keywords are preserved in the rewrite)
      2. rephrased question  →  _MediaAwareRetriever
                             (semantic search + metadata-filtered top-up
                              for video/image queries)
      3. history + input + chunks  →  Malibu  →  streaming answer

    Why _MediaAwareRetriever?
      Video transcript embeddings are dominated by speech content, not by
      the word "video". A user asking "summarise the video" gets near-zero
      cosine similarity against transcript chunks in a pure semantic search.
      The metadata-filtered pass guarantees video/image chunks always appear
      in context when the question signals that intent.
    """

    retriever = _MediaAwareRetriever(vectordb=vectordb, k=k)

    history_aware_retriever = create_history_aware_retriever(
        llm,
        retriever,
        _CONDENSE_PROMPT
    )

    answer_chain = create_stuff_documents_chain(
        llm,
        _ANSWER_PROMPT
    )

    return create_retrieval_chain(
        history_aware_retriever,
        answer_chain
    )


def build_message_history(history: list[dict]) -> list[BaseMessage]:
    """Convert [{"role": "user"/"assistant", "content": "..."}] dicts
    into LangChain BaseMessage objects expected by the chain.
    """
    messages: list[BaseMessage] = []

    for turn in history:
        role = turn.get("role", "")
        content = turn.get("content", "")

        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))

    return messages