# main.py
from utils import (
    load_documents,
    split_documents,
    build_vector_db,
    create_ollama_llm,
    create_qa_chain
)

def stream_response(generator):
    """Print streaming tokens nicely"""
    for chunk in generator:
        print(chunk, end="", flush=True)
    print("\n")


def log_step(msg):
    print("\n" + "=" * 60)
    print(msg)
    print("=" * 60 + "\n")


def main():
    log_step("1. Loading documents")
    docs = load_documents("./data")
    print(f"Loaded {len(docs)} documents")

    log_step("2. Splitting documents")
    chunks = split_documents(docs)
    print(f"Total chunks: {len(chunks)}")

    log_step("3. Building vector DB (Chroma + HF embeddings)")
    vectordb = build_vector_db(chunks)

    log_step("4. Loading Ollama model (local LLM)")
    llm = create_ollama_llm("mistral")  # or llama3, qwen, phi3, neural-chat, etc.

    log_step("5. Creating QA chain")
    qa_chain = create_qa_chain(llm, vectordb)

    log_step("Ready! Type 'exit' to quit")

    while True:
        q = input("\nAsk a question: ")
        if q.lower() == "exit":
            print("Goodbye!")
            break

        log_step("Answer:")
        result_iter = qa_chain.stream(q)
        stream_response(result_iter)


if __name__ == "__main__":
    main()
