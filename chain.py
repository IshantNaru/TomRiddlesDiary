from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document

from config import GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE
from vector_store import route_retrieval

_DETAILED_SUMMARY_PROMPT = ChatPromptTemplate.from_template("""
You are answering only from the provided context.
If the answer is not in the context, say that clearly.

When the query asks for a summary of a chapter, page range, abstract, or section:
- provide a detailed and faithful summary
- use evidence and specifics from the context
- avoid generic filler language
- explain key ideas, arguments, examples, and conclusions where present
- if the context is partial, explicitly say so
- structure the answer with headings or bullets if that improves clarity

Context:
{context}

Question:
{input}
""")

_MEMORY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are answering only from the provided context.
If the answer is not in the context, say that clearly.

When the query asks for a summary of a chapter, page range, abstract, or section:
- provide a detailed and faithful summary
- use evidence and specifics from the context
- avoid generic filler language
- explain key ideas, arguments, examples, and conclusions where present
- if the context is partial, explicitly say so
- structure the answer with headings or bullets if that improves clarity

Context:
{context}"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])

_MAP_PROMPT = ChatPromptTemplate.from_template("""
You are summarising one part of a larger document from the provided context only.
Write a dense, evidence-based partial summary capturing the important ideas, claims, examples, and takeaways.
Do not be generic.

Context:
{context}

Question:
{input}
""")

_REDUCE_PROMPT = ChatPromptTemplate.from_template("""
You are given multiple partial summaries from different parts of the same document.
Combine them into a coherent final answer to the user's query.
Preserve important details, major arguments, examples, and conclusions.
Avoid repetition and vague language.
If the combined summaries seem incomplete, say that the answer may be partial.

Partial summaries:
{context}

Question:
{input}
""")

_session_store = {}


def _get_session_history(session_id: str):
    if session_id not in _session_store:
        _session_store[session_id] = InMemoryChatMessageHistory()
    return _session_store[session_id]


def get_llm() -> ChatGroq:
    return ChatGroq(model=LLM_MODEL, api_key=GROQ_API_KEY, temperature=LLM_TEMPERATURE)


def get_chain(llm: ChatGroq, use_memory: bool = False):
    prompt = _MEMORY_PROMPT if use_memory else _DETAILED_SUMMARY_PROMPT
    return create_stuff_documents_chain(llm, prompt)


def _invoke_chain(chain, docs, query, use_memory=False, session_id="default"):
    if use_memory:
        chain_with_memory = RunnableWithMessageHistory(
            chain,
            _get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
        )
        out = chain_with_memory.invoke(
            {"context": docs, "input": query},
            config={"configurable": {"session_id": session_id}},
        )
    else:
        out = chain.invoke({"context": docs, "input": query})
    return out if isinstance(out, str) else str(out)


def _hierarchical_summarize(llm, docs, query: str):
    if not docs:
        return "I could not retrieve relevant context for that request."

    if len(docs) <= 8:
        simple_chain = create_stuff_documents_chain(llm, _DETAILED_SUMMARY_PROMPT)
        out = simple_chain.invoke({"context": docs, "input": query})
        return out if isinstance(out, str) else str(out)

    map_chain = create_stuff_documents_chain(llm, _MAP_PROMPT)
    partials = []
    batch_size = 6
    for i in range(0, len(docs), batch_size):
        batch = docs[i:i + batch_size]
        part = map_chain.invoke({"context": batch, "input": query})
        partials.append(part if isinstance(part, str) else str(part))

    reduce_chain = create_stuff_documents_chain(
        llm,
        _REDUCE_PROMPT,
        document_prompt=ChatPromptTemplate.from_template("{page_content}")
    )
    partial_docs = [Document(page_content=p) for p in partials]
    out = reduce_chain.invoke({"context": partial_docs, "input": query})
    return out if isinstance(out, str) else str(out)


def retrieve_answers(query: str, chain, vectorstore, embeddings, corpus_meta: dict, use_memory: bool = False, session_id: str = "default") -> str:
    docs, route = route_retrieval(query, vectorstore, embeddings, corpus_meta)

    if route.startswith("page_count:"):
        count = route.split(":", 1)[1]
        return f"The document has {count} pages."

    if route.startswith("chapter:") or route.startswith("pages:"):
        llm = get_llm()
        return _hierarchical_summarize(llm, docs, query)

    if not docs:
        return "I could not retrieve relevant context for that request."

    return _invoke_chain(chain, docs, query, use_memory=use_memory, session_id=session_id)
