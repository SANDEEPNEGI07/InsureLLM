from functools import lru_cache
from hashlib import sha256

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage, convert_to_messages
from langchain_ollama import ChatOllama, OllamaEmbeddings

from rag.config import CHAT_MODEL, EMBEDDING_MODEL, OLLAMA_BASE_URL, RETRIEVAL_K, VECTOR_DB

SYSTEM_PROMPT = """You are a knowledgeable, friendly assistant representing Insurellm.
Use the retrieved context when relevant. If you don't know the answer, say so.
Context:
{context}
"""


class RagUnavailableError(RuntimeError):
    """The RAG service is missing a prerequisite."""


@lru_cache
def get_vector_store() -> Chroma:
    model_id = sha256(EMBEDDING_MODEL.encode()).hexdigest()[:16]
    return Chroma(
        persist_directory=str(VECTOR_DB),
        collection_name=f"ollama-{model_id}",
        embedding_function=OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL),
    )


@lru_cache
def get_chat_model() -> ChatOllama:
    return ChatOllama(model=CHAT_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)


def fetch_context(question: str, k: int = RETRIEVAL_K) -> list[Document]:
    if not (VECTOR_DB / "chroma.sqlite3").is_file():
        raise RagUnavailableError("Build the search index with rag-ingest first.")
    store = get_vector_store()
    if not store.get(limit=1, include=[])["ids"]:
        raise RagUnavailableError("Build the search index with rag-ingest first.")
    return store.similarity_search(question, k=k)


def answer_question(
    question: str, history: list[dict[str, str]] | None = None
) -> tuple[str, list[Document]]:
    history = history or []
    queries = [message["content"] for message in history if message["role"] == "user"]
    docs = fetch_context("\n".join([*queries, question]))
    context = "\n\n".join(doc.page_content for doc in docs)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT.format(context=context)),
        *convert_to_messages(history),
        HumanMessage(content=question),
    ]
    return get_chat_model().invoke(messages).text, docs
