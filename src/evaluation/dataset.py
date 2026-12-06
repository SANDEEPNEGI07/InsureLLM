import json
from pathlib import Path

from pydantic import BaseModel, Field

from rag.config import PROJECT_ROOT

DATASET_DIR = Path(__file__).parent


class TestQuestion(BaseModel):
    """A test question with expected keywords and reference answer."""

    question: str = Field(description="The question to ask the RAG system")
    keywords: list[str] = Field(description="Keywords that must appear in retrieved context")
    reference_answer: str = Field(description="The reference answer for this question")
    category: str = Field(description="Question category (e.g., direct_fact, spanning, temporal)")


def load_tests() -> list[TestQuestion]:
    """Load test questions from JSONL file."""
    path = PROJECT_ROOT / "Tests" / "tests.local.jsonl"
    if not path.is_file():
        path = DATASET_DIR / "tests.jsonl"
    with path.open(encoding="utf-8") as file:
        return [TestQuestion(**json.loads(line)) for line in file if line.strip()]
