import logging
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from httpx import RequestError
from ollama import ResponseError

from rag.schemas import ChatRequest, ChatResponse, SourceChunk
from rag.service import RagUnavailableError, answer_question

logger = logging.getLogger(__name__)
app = FastAPI(title="Insurellm RAG API")


@app.get("/", include_in_schema=False)
def chat_page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("chat.html"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        answer, docs = answer_question(
            request.question, [message.model_dump() for message in request.history]
        )
    except RagUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (ConnectionError, RequestError) as error:
        raise HTTPException(status_code=503, detail="Could not reach Ollama. Check that it is running.") from error
    except ResponseError as error:
        logger.warning("Ollama request failed with status %s", error.status_code)
        detail = "Ollama model unavailable. Check that the configured models are installed."
        if error.status_code != 404:
            detail = "Ollama could not complete the model request."
        raise HTTPException(status_code=502, detail=detail) from error

    return ChatResponse(
        answer=answer,
        sources=[
            SourceChunk(
                source=str(doc.metadata.get("source", "Unknown")),
                doc_type=doc.metadata.get("doc_type"),
                content=doc.page_content,
            )
            for doc in docs
        ],
    )


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8000)
