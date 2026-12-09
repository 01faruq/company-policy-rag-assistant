from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from policy_qa.schemas import AskRequest, AskResponse, HealthResponse

app = FastAPI()

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid request: question must be a non-empty string (max 1000 chars)."}
    )

@app.exception_handler(Exception)
async def internal_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"error": "Internal Server Error"}
    )

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        
    )


@app.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest):
    return AskResponse(
        question=payload.question,
        answered=False,
        answer="Not implemented yet!",
        citations=[]
    )