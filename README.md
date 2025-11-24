# langchain_qna_hf

Small demo project that builds a local vector DB from text files and runs a retrieval-based QA chain (uses LangChain + HuggingFace embeddings + local Ollama LLM Model + Chroma). Utilities live in `utils.py`.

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

## Add to GitHub (quick)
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

## Add to GitHub (quick)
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
