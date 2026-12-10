from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from policy_qa.config import settings
from policy_qa.generator import PolicyGenerator
from policy_qa.ingest import ingest_policies
from policy_qa.retriever import PolicyRetriever
from policy_qa.schemas import AskRequest, AskResponse, HealthResponse
from policy_qa.service import PolicyQAService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    chunks = ingest_policies(settings.policies_dir)
    retriever = PolicyRetriever(chunks)
    generator = PolicyGenerator(
        api_key=settings.groq_api_key,
        model=settings.llm_model,
    )
    app.state.qa_service = PolicyQAService(
        retriever=retriever,
        generator=generator,
        top_k=settings.top_k,
    )
    yield


app = FastAPI(title="Company Policy Q&A Assistant", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid request: question must be a non-empty string up to 1000 characters."},
    )


@app.exception_handler(Exception)
async def internal_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error during request: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error."},
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ok")


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request):
    return request.app.state.qa_service.answer(payload.question)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("policy_qa.main:app", host="0.0.0.0", port=settings.port)