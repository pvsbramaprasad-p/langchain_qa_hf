# langchain_qna_hf

A local retrieval-based Q&A system that combines LangChain, HuggingFace embeddings, Chroma vector database, and Ollama for running powerful LLMs locally. Load documents, build a searchable vector DB, and ask questions with context-aware answers.

## Features

- **Multi-format document support**: .txt, .pdf, .docx, .pptx
- **Local embeddings**: HuggingFace `sentence-transformers/all-MiniLM-L6-v2`
- **Local LLM**: Ollama (Mistral by default, swap to any Ollama model)
- **Persistent vector DB**: Chroma with automatic fallback to existing DB
- **Streaming responses**: Token-by-token output for interactive Q&A
- **Configurable chunking**: Overlapping chunks for better context retrieval

## Project Structure

- `config.py` — Centralized configuration (model, paths, chunk sizes, supported file types)
- `utils.py` — Core utility functions for document loading, embedding, and QA pipelines
- `main.py` — Interactive Q&A command-line interface
- `data/` — Place your documents here (.txt, .pdf, .docx, .pptx)
- `db/` — Persisted Chroma vector database

## Configuration

Edit `config.py` to customize:

```python
DATA_DIR = "./data"                              # Document directory
DB_DIR = "./db"                                  # Vector DB directory
OLLAMA_MODEL = "mistral:latest"                  # Change LLM (e.g., "llama3", "phi3")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # HuggingFace model
CHUNK_SIZE = 800                                 # Chunk size for splitting
CHUNK_OVERLAP = 200                              # Overlap between chunks
TOP_K = 4                                        # Top K documents to retrieve
```

**Supported file types** are configurable via `SUPPORTED_EXTENSIONS` dict in `config.py`.

## Installation

### Prerequisites
- Python 3.8+
- Ollama installed and running locally

### Setup

1. Create and activate a virtual environment (recommended):

**PowerShell:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**CMD:**
```cmd
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies:
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

### Interactive Q&A

1. Add documents to `./data/` (supports .txt, .pdf, .docx, .pptx)
2. Run the main script:

```bash
python main.py
```

On first run, the script will:
- Load and process all documents from `./data/`
- Split them into overlapping chunks
- Build a Chroma vector database in `./db/`
- Initialize the Ollama model

Subsequent runs will load the existing database automatically (delete `./db/` and rerun to re-ingest).

3. Interactive prompt appears — ask questions:
```
Ask a question: What is AI in healthcare?
```

Type `exit` or Ctrl+C to quit.

### Utility Functions

Use these in Python scripts or REPL:

```python
from utils import (
    load_documents,
    split_documents,
    build_or_load_vector_db,
    create_ollama_llm,
    create_qa_chain,
)

# Load documents
docs = load_documents("./data")

# Split into chunks
chunks = split_documents(docs)

# Build or load vector DB
vectordb = build_or_load_vector_db(documents=chunks)

# Create LLM and QA chain
llm = create_ollama_llm("mistral:latest")
qa_chain = create_qa_chain(llm, vectordb, k=4)

# Ask a question
result = qa_chain.invoke("Your question here")
print(result)
```

### Supported Document Formats

| Format | Loader | Extension |
|--------|--------|-----------|
| Plain text | TextLoader | .txt |
| PDF | PyPDFLoader | .pdf |
| Word documents | Docx2txtLoader | .docx |
| PowerPoint | UnstructuredPowerPointLoader | .pptx |

To add new formats, update `SUPPORTED_EXTENSIONS` in `config.py` and `_LOADER_MAP` in `utils.py`.
from utils import create_ollama_llm, create_qa_chain
llm = create_ollama_llm("mistral:latest")
chain = create_qa_chain(llm, vectordb, k=4)

# run (example depends on your chain interface; if chain is a Runnable-style object):
result = chain.invoke({"question": "What is X?"})  # or use chain.run / chain(...) depending on implementation
print(result)
```

Note: Ollama usage requires Ollama installed and running if you use `create_ollama_llm`. Replace with another LLM if you don't use Ollama.

## VS Code tips
- Select the correct Python interpreter: Ctrl+Shift+P → `Python: Select Interpreter`.
- If imports are flagged by the language server but runtime works, you can add `# type: ignore` to the import line temporarily.
- Restart VS Code after installing new packages.

## Add to GitHub
```powershell
git init
git add .
git commit -m "Initial commit"
git branch -M main
# using GitHub CLI:
gh auth login
gh repo create YOUR_USER/langchain_qna_hf --public --source=. --remote=origin --push
# OR add remote and push:
git remote add origin https://github.com/YOUR_USER/langchain_qna_hf.git
git push -u origin main
```

## Troubleshooting
- "Import could not be resolved": ensure packages are installed in the same interpreter VS Code uses.
- If a package API changed upstream, check package docs and update imports accordingly.
- For runtime errors with Ollama, ensure the Ollama service is installed and accessible.

If you'd like, I can add a small demo script (e.g., `scripts/demo.py`) and a more detailed CI/workflow.// filepath: c:\Users\ram_p\hands-on\langchain_qna_hf\README.md
# langchain_qna_hf

Small demo project that builds a local vector DB from text files and runs a retrieval-based QA chain (uses LangChain + HuggingFace embeddings + Chroma). Utilities live in `utils.py`.

## Contents
- utils.py — helper functions:
  - load_documents(path="./data")
  - split_documents(documents, chunk_size=800, chunk_overlap=200)
  - build_vector_db(documents, persist_directory="./db")
  - create_ollama_llm(model_name="mistral:latest")
  - create_qa_chain(llm, vectordb, k=4)

## Requirements
Install from the provided requirements file:
PowerShell / CMD:
```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you prefer a virtual environment (recommended):
PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
CMD:
```cmd
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Quick start (example)
1. Put plain `.txt` files into `./data/`.
2. Build the vector DB (run a small script or use REPL):

Python REPL example:
```python
from utils import load_documents, split_documents, build_vector_db
docs = load_documents("./data")
chunks = split_documents(docs)
vectordb = build_vector_db(chunks, persist_directory="./db")
print("DB ready:", vectordb)
```

3. Create an LLM and QA chain:
```python
from utils import create_ollama_llm, create_qa_chain
llm = create_ollama_llm("mistral:latest")
chain = create_qa_chain(llm, vectordb, k=4)

# run (example depends on your chain interface; if chain is a Runnable-style object):
result = chain.invoke({"question": "What is X?"})  # or use chain.run / chain(...) depending on implementation
print(result)
```

Note: Ollama usage requires Ollama installed and running if you use `create_ollama_llm`. Replace with another LLM if you don't use Ollama.

## VS Code tips
- Select the correct Python interpreter: Ctrl+Shift+P → `Python: Select Interpreter`.
- If imports are flagged by the language server but runtime works, you can add `# type: ignore` to the import line temporarily.
- Restart VS Code after installing new packages.

## Add to GitHub
```powershell
git init
git add .
git commit -m "Initial commit"
git branch -M main
# using GitHub CLI:
gh auth login
gh repo create YOUR_USER/langchain_qna_hf --public --source=. --remote=origin --push
# OR add remote and push:
git remote add origin https://github.com/YOUR_USER/langchain_qna_hf.git
git push -u origin main
```

## Troubleshooting
- "Import could not be resolved": ensure packages are installed in the same interpreter VS Code uses.
- If a package API changed upstream, check package docs and update imports accordingly.
- For runtime errors with Ollama, ensure the Ollama service is installed and accessible.