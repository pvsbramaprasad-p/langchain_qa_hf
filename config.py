# config.py
# Central configuration — change model, paths, and tuning params here only.

DATA_DIR = "./data"
DB_DIR = "./db"

OLLAMA_MODEL = "mistral:latest"         # swap to "llama3", "phi3", "qwen", etc.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
TOP_K = 4                               # number of chunks retrieved per query

# Supported file extensions and their LangChain loader class names.
# To add a new format, register it here — no other file needs to change.
SUPPORTED_EXTENSIONS = {
    ".txt":  "TextLoader",
    ".pdf":  "PyPDFLoader",
    ".docx": "Docx2txtLoader",
    ".pptx": "UnstructuredPowerPointLoader",
}
