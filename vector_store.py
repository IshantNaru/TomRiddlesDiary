import re
import torch
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

from config import (
    PINECONE_API_KEY, PINECONE_INDEX_NAME, PINECONE_CLOUD,
    PINECONE_REGION, PINECONE_METRIC, EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL, TOP_K,
)


def get_embeddings() -> HuggingFaceEmbeddings:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Initialising embedding model '{EMBEDDING_MODEL}' on {device}")
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )


def _init_pinecone() -> Pinecone:
    return Pinecone(api_key=PINECONE_API_KEY)


def _ensure_index(pc: Pinecone) -> None:
    if PINECONE_INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSIONS,
            metric=PINECONE_METRIC,
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )


def _clear_index(pc: Pinecone) -> None:
    pc.Index(PINECONE_INDEX_NAME).delete(delete_all=True)
    print("Existing vectors cleared.")


def get_vectorstore(embeddings, ingest_chunks=None, clear_existing: bool = False) -> PineconeVectorStore:
    pc = _init_pinecone()
    _ensure_index(pc)

    if ingest_chunks:
        if clear_existing:
            _clear_index(pc)
        vectorstore = PineconeVectorStore.from_documents(
            ingest_chunks,
            embedding=embeddings,
            index_name=PINECONE_INDEX_NAME,
        )
    else:
        vectorstore = PineconeVectorStore(
            index_name=PINECONE_INDEX_NAME,
            embedding=embeddings,
        )

    print("Vectorstore ready.")
    return vectorstore


def retrieve_query(query: str, vectorstore: PineconeVectorStore, embeddings, top_k: int = TOP_K):
    return vectorstore.similarity_search_by_vector(embeddings.embed_query(query), k=top_k)


def extract_page_range(query: str):
    match = re.search(r"page[s]?\s+(\d+)\s*(?:to|-|through)\s*(\d+)", query.lower())
    if match:
        return int(match.group(1)), int(match.group(2))
    single = re.search(r"page\s+(\d+)\b", query.lower())
    if single:
        p = int(single.group(1))
        return p, p
    return None


def extract_chapter_number(query: str):
    match = re.search(r"chapter\s+(\d+|[ivxlcdm]+)", query.lower())
    return match.group(1).lower() if match else None


def get_docs_by_page_range(vectorstore: PineconeVectorStore, start: int, end: int, per_page_k: int = 3):
    docs = []
    for page in range(start, end + 1):
        page_docs = vectorstore.similarity_search(
            f"content from page {page}",
            k=per_page_k,
            filter={"page": page},
        )
        docs.extend(page_docs)
    unique = {}
    for d in docs:
        key = (d.metadata.get("source"), d.metadata.get("page"), d.page_content[:120])
        unique[key] = d
    return list(unique.values())


def get_docs_by_chapter(vectorstore: PineconeVectorStore, chapter: str, per_query_k: int = 40):
    return vectorstore.similarity_search(
        f"chapter {chapter}",
        k=per_query_k,
        filter={"chapter": chapter},
    )


def route_retrieval(query: str, vectorstore: PineconeVectorStore, embeddings, corpus_meta: dict):
    q = query.lower()

    if "how many pages" in q or "number of pages" in q or "total pages" in q:
        if corpus_meta:
            first_doc = next(iter(corpus_meta.values()))
            return [], f"page_count:{first_doc.get('page_count', 'unknown')}"

    if "abstract" in q:
        docs = vectorstore.similarity_search("abstract summary", k=10, filter={"section_hint": "abstract"})
        if docs:
            return docs, "abstract"

    if "introduction" in q:
        docs = vectorstore.similarity_search("introduction summary", k=10, filter={"section_hint": "introduction"})
        if docs:
            return docs, "introduction"

    if "conclusion" in q:
        docs = vectorstore.similarity_search("conclusion summary", k=10, filter={"section_hint": "conclusion"})
        if docs:
            return docs, "conclusion"

    page_range = extract_page_range(q)
    if page_range:
        start, end = page_range
        docs = get_docs_by_page_range(vectorstore, start, end)
        return docs, f"pages:{start}-{end}"

    chapter = extract_chapter_number(q)
    if chapter:
        docs = get_docs_by_chapter(vectorstore, chapter)
        if docs:
            return docs, f"chapter:{chapter}"

    docs = retrieve_query(query, vectorstore, embeddings, top_k=TOP_K)
    return docs, "general"
