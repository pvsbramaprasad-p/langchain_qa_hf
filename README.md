# RAG Assistant

A Retrieval-Augmented Generation (RAG) pipeline that answers natural-language
questions over enterprise documents. Supports `.txt`, `.pdf`, `.docx`, and
`.pptx` — including **images** (Tesseract OCR) and **embedded videos**
(Whisper transcription). Features conversation memory and a media-aware
retriever that surfaces video/image chunks when relevant.

## Architecture

```
./data/  ──► Loaders ──► Whisper (video) ──► Tesseract OCR (images)
                                                                │
                                                                ▼
                                RecursiveCharacterTextSplitter  (800 chars, 200 overlap)
                                                                │
                                                                ▼
                                HuggingFace all-MiniLM-L6-v2  (local embedding)
                                                                │
                                                                ▼
                                                 ChromaDB  (vector store, local)

Per question:
        1. Condense history + question → standalone question (POOLSIDE_MODEL)
        2. MediaAwareRetriever: semantic search + metadata filter for media
        3. Answer using context + question (POOLSIDE_MODEL)
```

## Project structure

- `config.py`          — All settings via environment variables
- `utils.py`           — Full pipeline logic
- `main.py`            — CLI entry point (memory-enabled)
- `api.py`             — FastAPI server (stateless memory)
- `inspect_db.py`      — ChromaDB query and inspection tool
- `ChatBot.jsx`        — React chatbot component
- `requirements.txt`   — Python dependencies
- `data/`              — Drop documents here

## Quick start

1. Install dependencies

```bash
pip install -r requirements.txt
```

Install OS-level binaries as needed:

```bash
# macOS
brew install tesseract ffmpeg
# Windows: install Tesseract and FFmpeg manually
```

2. Configure environment variables

```bash
export POOLSIDE_BASE_URL=https://poolside.com/
export POOLSIDE_API_KEY=ps-xxxxx
export POOLSIDE_SSL_VERIFY=false  # only for testing
```

3. Add documents and run

```bash
cp *.pdf *.pptx *.docx ./data/
python main.py
```

4. Run the API server

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
# Swagger UI → http://localhost:8000/docs
```

## Conversation memory

Memory is stateless on the server — the client sends the full history with each
request. The history plus new question are rewritten into a standalone question
before retrieval to keep multi-turn retrieval quality high. In the CLI type
`clear` to reset the session history.

## Media-aware retrieval

A plain semantic search can miss relevant video/image chunks. The
`MediaAwareRetriever` runs a metadata-filtered top-up alongside semantic search
when the query contains keywords like `video`, `transcript`, `image`,
`diagram`, etc., guaranteeing media chunks appear in the context window.

## Inspect and query ChromaDB

```bash
# Verify video transcripts and image OCR chunks are indexed
python inspect_db.py --verify

# Overall summary — counts by file_type and source
python inspect_db.py

# Show all video transcript chunks
python inspect_db.py --type pptx_video

# Show image OCR chunks from a specific file
python inspect_db.py --type pptx_image --file onboarding.pptx

# Semantic search — see what the retriever would find
python inspect_db.py --search "summary of the video"
python inspect_db.py --search "workflow steps" --n 10

# Force search within a content type
python inspect_db.py --search "onboarding steps" --type pptx_video

# Metadata filter queries
python inspect_db.py --query "file_type=pptx_video"
python inspect_db.py --query "file_type=pptx_image AND pptx_name=onboarding.pptx"
python inspect_db.py --query "content_type=video_transcript"
```

## Postman testing

Non-streaming (full JSON):

```
POST http://localhost:8000/chat
Content-Type: application/json
{ "question": "What is the authentication workflow?" }
```

Follow-up with history:

```
POST http://localhost:8000/chat
{
        "question": "Can you explain that in simpler terms?",
        "chat_history": [
                { "role": "user",      "content": "What is the authentication workflow?" },
                { "role": "assistant", "content": "It uses OAuth with the client ID..." }
        ]
}
```

Streaming (SSE):

```
POST http://localhost:8000/chat/stream
Content-Type: application/json
{ "question": "Summarise the video transcript" }
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `POOLSIDE_BASE_URL` | _(required)_ | Enterprise Poolside URL |
| `POOLSIDE_API_KEY`  | _(required)_ | ps-xxxxx token |
| `POOLSIDE_MODEL`    | malibu | Chat model |
| `POOLSIDE_SSL_VERIFY` | true | Set to `false` for internal CA (testing) |
| `VECTOR_STORE`      | chroma | Vector store |
| `IMAGE_BACKEND`     | ocr | `ocr`, `vision_llm`, or `skip` |
| `WHISPER_MODEL`     | base | `tiny/base/small/medium/large` |
| `TOP_K`             | 4 | Chunks retrieved per question |
| `CHUNK_SIZE`        | 800 | Characters per chunk |

## Supported content

| Content | File | Tool |
|---|---:|---|
| Slide text | `.pptx` | UnstructuredPowerPointLoader |
| Embedded video audio | `.pptx` | Whisper |
| Embedded images | `.pptx` | Tesseract OCR |
| Page text | `.pdf` | PyPDFLoader |
| Embedded images | `.pdf` | PyMuPDF + Tesseract |
| Body text | `.docx` | Docx2txtLoader |
| Plain text | `.txt` | TextLoader |

## Re-indexing

```bash
rm -rf ./db && python main.py  # rebuild ChromaDB
```
