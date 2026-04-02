# main.py
import os

from utils import (
    load_documents,
    split_documents,
    build_or_load_vector_db,
    create_ollama_llm,
    create_qa_chain,
)
import config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def stream_response(generator):
    """Print streaming tokens as they arrive, then add a blank line."""
    try:
        for chunk in generator:
            print(chunk, end="", flush=True)
        print("\n")
    except Exception as e:
        print(f"\n[Stream error]: {e}\n")


def log_step(msg: str):
    print("\n" + "=" * 60)
    print(msg)
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    db_exists = (
        os.path.exists(config.DB_DIR)
        and os.listdir(config.DB_DIR)
    )

    # --- Ingestion (skipped if DB already exists) --------------------------
    if db_exists:
        log_step("Vector DB found — skipping ingestion")
        print(f"Using existing DB at '{config.DB_DIR}'.")
        print("Delete that folder and rerun to re-ingest your documents.")
        vectordb = build_or_load_vector_db()
    else:
        log_step("1. Loading documents")
        docs = load_documents(config.DATA_DIR)

        log_step("2. Splitting documents")
        chunks = split_documents(docs)

        log_step("3. Building vector DB")
        vectordb = build_or_load_vector_db(documents=chunks)

    # --- Model + chain setup -----------------------------------------------
    log_step("Loading Ollama model")
    llm = create_ollama_llm(config.OLLAMA_MODEL)
    print(f"Model: {config.OLLAMA_MODEL}")

    log_step("Creating QA chain")
    qa_chain = create_qa_chain(llm, vectordb)

    log_step("Ready! Accepts .txt / .pdf / .docx / .pptx  |  type 'exit' to quit")

    # --- Interactive Q&A loop ----------------------------------------------
    while True:
        try:
            q = input("\nAsk a question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not q:
            continue

        if q.lower() == "exit":
            print("Goodbye!")
            break

        log_step("Answer:")
        stream_response(qa_chain.stream(q))


if __name__ == "__main__":
    main()
