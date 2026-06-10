from pydantic import BaseModel


class QueryRequest(BaseModel):
    query: str


class ConfidenceSignals(BaseModel):
    vector_sim: float
    reranker_score: float
    logprob_score: float
    consistency_score: float


class ConfidenceResult(BaseModel):
    score: float
    label: str
    signals: ConfidenceSignals


class QueryResponse(BaseModel):
    answer: str
    confidence: ConfidenceResult
    sources: list[str]
