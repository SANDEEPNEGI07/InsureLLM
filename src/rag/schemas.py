from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

MessageText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: MessageText


class ChatRequest(BaseModel):
    question: MessageText
    history: list[ChatMessage] = Field(default_factory=list)


class SourceChunk(BaseModel):
    source: str
    doc_type: str | None
    content: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
