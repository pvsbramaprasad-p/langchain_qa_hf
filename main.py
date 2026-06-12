# =============================================================================
# main.py
# CLI entry point — memory-enabled conversation loop.
#
# Each turn passes the full chat_history to the chain so it can rephrase
# follow-up questions into standalone queries before hitting the retriever.
# =============================================================================

import os

import config
from utils import (
    load_documents,
    split_documents,
    build_or_load_vector_db,
    create_llm,
    create_qa_chain,
    build_message_history,
)


def _log(msg: str) -> None:
    print("\n" + "=" * 60)
    print(msg)
    print("=" * 60 + "\n")


def _stream(generator) -> str:
    """Print streaming tokens and return the full answer string."""
    full = []

    try:
        for chunk in generator:
            # create_retrieval_chain streams dicts with key "answer"
            token = chunk.get("answer", "") if isinstance(chunk, dict) else ""

            if token:
                print(token, end="", flush=True)
                full.append(token)

        print("\n")

    except Exception as exc:
        print(f"\n[Stream error]: {exc}\n")

    return "".join(full)


def _needs_ingest() -> bool:
    """Return True when the vector store has no data and ingestion is required."""
    return not (
        os.path.exists(config.DB_DIR)
        and os.listdir(config.DB_DIR)
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    store_label = config.VECTOR_STORE.upper()

    # ── 1. Vector store ──────────────────────────────────────────────────
    _log(f"1. Vector store [{store_label}]")

    if _needs_ingest():
        _log("2. First run — ingesting all documents")

        print(
            "  Text, images (OCR), and video transcripts "
            "will all be indexed.\n"
        )

        docs = load_documents(config.DATA_DIR)
        chunks = split_documents(docs)
        vectordb = build_or_load_vector_db(documents=chunks)

    else:
        print(
            f"Existing ChromaDB found at "
            f"'{config.DB_DIR}'. Delete to re-index.\n"
        )
        vectordb = build_or_load_vector_db()

    # ── 2. LLM + QA chain ────────────────────────────────────────────────
    _log("3. Loading Poolside Malibu")
    llm = create_llm()

    _log("4. Building memory-enabled QA chain")
    qa_chain = create_qa_chain(llm, vectordb)

    _log(
        f"Ready!\n"
        f"  LLM           : Poolside Malibu ({config.POOLSIDE_MODEL})\n"
        f"  Vector store  : {store_label}\n"
        f"  Image backend : {config.IMAGE_BACKEND}\n"
        f"  Whisper model : {config.WHISPER_MODEL}\n"
        f"  Memory        : enabled "
        f"(conversation history per session)\n"
        f"  Type 'exit' to quit | "
        f"'clear' to reset conversation history"
    )

    # ── In-process conversation history ──────────────────────────────────
    # Format:
    # [
    #   {"role": "user", "content": "..."},
    #   {"role": "assistant", "content": "..."}
    # ]
    #
    # Owned by the CLI process — not persisted across restarts.
    history: list[dict] = []

    while True:
        try:
            question = input("\nAsk a question: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if question.lower() == "clear":
            history.clear()
            print("Conversation history cleared.")
            continue

        _log("Answer:")

        # Convert history list → LangChain BaseMessage objects
        lc_history = build_message_history(history)

        # Stream the response
        answer = _stream(
            qa_chain.stream(
                {
                    "input": question,
                    "chat_history": lc_history,
                }
            )
        )

        # Append this turn to history for the next question
        if answer:
            history.append(
                {
                    "role": "user",
                    "content": question,
                }
            )

            history.append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )


if __name__ == "__main__":
    main()
