from hashlib import sha256

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import KNOWLEDGE_BASE
from rag.service import get_vector_store


def load_documents() -> list[Document]:
    documents = []
    for path in sorted(KNOWLEDGE_BASE.rglob("*.md")):
        relative_path = path.relative_to(KNOWLEDGE_BASE)
        content = path.read_text(encoding="utf-8")
        if content.strip():
            documents.append(Document(
                page_content=content,
                metadata={
                    "source": relative_path.as_posix(),
                    "doc_type": relative_path.parts[0] if len(relative_path.parts) > 1 else "general",
                },
            ))
    return documents


def main() -> None:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)
    chunks = splitter.split_documents(load_documents())
    if not chunks:
        raise SystemExit(f"No Markdown content found in {KNOWLEDGE_BASE}")
    store = get_vector_store()
    previous_ids = set(store.get(include=[])["ids"])
    ids = [
        sha256(f"{index}\0{chunk.metadata['source']}\0{chunk.page_content}".encode()).hexdigest()
        for index, chunk in enumerate(chunks)
    ]
    for start in range(0, len(chunks), 256):
        batch = slice(start, start + 256)
        store.add_documents(chunks[batch], ids=ids[batch])
    stale_ids = sorted(previous_ids.difference(ids))
    for start in range(0, len(stale_ids), 256):
        store.delete(ids=stale_ids[start:start + 256])
    print(f"Indexed {len(chunks):,} chunks")


if __name__ == "__main__":
    main()
