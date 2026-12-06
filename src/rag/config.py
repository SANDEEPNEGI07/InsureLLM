import os
from pathlib import Path

from dotenv import load_dotenv


def _project_root() -> Path:
    module_path = Path(__file__).resolve()
    if module_path.parent.parent.name == "src":
        return module_path.parents[2]
    return Path.cwd()


PROJECT_ROOT = _project_root()
load_dotenv(PROJECT_ROOT / ".env")

KNOWLEDGE_BASE = Path(os.getenv("RAG_KNOWLEDGE_BASE", PROJECT_ROOT / "knowledge-base"))
VECTOR_DB = Path(os.getenv("RAG_VECTOR_DB", PROJECT_ROOT / "vector_db"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
CHAT_MODEL = os.getenv("RAG_CHAT_MODEL", "qwen2.5:3b")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "nomic-embed-text")
RETRIEVAL_K = 10
