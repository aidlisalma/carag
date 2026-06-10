from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.dto import QueryRequest, QueryResponse
from src.api.service import run_query

app = FastAPI(title="CARAG", description="Confidence-Aware Adaptive RAG for cybersecurity")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    q = request.query.strip()
    if not q:
        raise HTTPException(status_code=422, detail="Query must not be empty")
    return run_query(q)
