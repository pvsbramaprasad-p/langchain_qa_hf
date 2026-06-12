# =============================================================================
# config.py
# All runtime settings in one place. Every value reads from an environment
# variable first, so the same code runs on a laptop and in production.
# =============================================================================

import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = os.getenv("DATA_DIR", "./data")   # source documents
DB_DIR   = os.getenv("DB_DIR", "./db")       # vector DB persistence folder

# ---------------------------------------------------------------------------
# Poolside LLM — used for chat (Malibu)
# ---------------------------------------------------------------------------
POOLSIDE_BASE_URL = os.getenv("POOLSIDE_BASE_URL", "")
POOLSIDE_API_KEY  = os.getenv("POOLSIDE_API_KEY", "")
POOLSIDE_MODEL    = os.getenv("POOLSIDE_MODEL", "malibu")
VISION_MODEL      = os.getenv("VISION_MODEL", "malibu")

# SSL verification (disable only for local testing)
POOLSIDE_SSL_VERIFY = os.getenv("POOLSIDE_SSL_VERIFY", "true").lower() != "false"

# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------
VECTOR_STORE = os.getenv("VECTOR_STORE", "chroma")

# ---------------------------------------------------------------------------
# Embeddings & retrieval
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP   = int(os.getenv("CHUNK_OVERLAP", "200"))
TOP_K           = int(os.getenv("TOP_K", "4"))

# ---------------------------------------------------------------------------
# Video transcription (Whisper)
# ---------------------------------------------------------------------------
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")

# ---------------------------------------------------------------------------
# Image processing
# ---------------------------------------------------------------------------
IMAGE_BACKEND  = os.getenv("IMAGE_BACKEND", "ocr")
IMAGE_MIN_SIZE = int(os.getenv("IMAGE_MIN_SIZE", "100"))