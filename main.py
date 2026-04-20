from config import DOCUMENT_PATH
from preprocessing import read_doc, divide_doc, save_corpus_meta, load_corpus_meta
from vector_store import get_embeddings, get_vectorstore
from chain import get_llm, get_chain, retrieve_answers


def main():
    embeddings = get_embeddings()
    llm = get_llm()

    print("\nSelect document mode:")
    print("  1 → Upload new document (replaces existing index)")
    print("  2 → Add new document to existing index")
    print("  3 → Skip upload, use existing index\n")
    mode = input("Enter 1, 2, or 3: ").strip()

    if mode in ("1", "2"):
        print("\nReading and processing documents...")
        docs, corpus_meta = read_doc(DOCUMENT_PATH)
        if not docs:
            print("No documents found or no text extracted. Exiting.")
            return
        print("Dividing documents into chunks...")
        chunks = divide_doc(docs)
        clear = mode == "1"
        vectorstore = get_vectorstore(embeddings, ingest_chunks=chunks, clear_existing=clear)
        save_corpus_meta(corpus_meta)
        print("Documents processed and uploaded successfully.")
    elif mode == "3":
        vectorstore = get_vectorstore(embeddings)
        corpus_meta = load_corpus_meta()
        print("Using existing vector database.")
    else:
        print("Invalid input. Please restart and enter 1, 2, or 3.")
        return

    print("\nSelect chat mode:")
    print("  y → Enable memory")
    print("  n → No memory\n")
    use_memory = input("Enable memory? (y/n): ").strip().lower() == "y"
    chain = get_chain(llm, use_memory=use_memory)

    print("\n------------------------ TomRiddleDiary -------------------------")
    print("Try queries like:")
    print("  - what is the document about? also give its name")
    print("  - summarize chapter 5")
    print("  - in context to chapter 5 what is ...")
    print("  - summarize the abstract")
    print("  - summarize the main points from page 47 to 98")
    print("  - explain page 2")
    print("  - how many pages are there in the document")
    print("Type 'exit' or press Ctrl+C to quit.\n")

    try:
        while True:
            query = input("Enter your query: ").strip()
            if not query:
                continue
            if query.lower() == "exit":
                print("\n------------------------- Goodbye! -------------------------")
                break
            answer = retrieve_answers(query, chain, vectorstore, embeddings, corpus_meta, use_memory)
            print(f"\nAnswer: {answer}\n")
    except KeyboardInterrupt:
        print("\n\n------------------------- Goodbye! -------------------------")


if __name__ == "__main__":
    main()
