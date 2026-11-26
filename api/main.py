
"""
REST API for the RAG pipeline.

Builds the pipeline ONCE at startup (embeddings + Chroma store + cross-encoder
reranker are expensive to load) and reuses it for every request, instead of
reconstructing it per call.

    GET  /health          -- liveness check
    POST /query           -- full answer, plus the retrieved context
    POST /query/stream    -- same, but the answer streams token-by-token

Run with:
    uvicorn api.main:app --reload
"""

from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.generator import generate_stream
from src.rag_pipeline import RagPipeline

load_dotenv()

pipeline: RagPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    pipeline = RagPipeline()   # loads the store + reranker once, not per-request
    yield
    pipeline = None


app = FastAPI(title="RAG Eval Project API", lifespan=lifespan)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)


class QueryResponse(BaseModel):
    query: str
    answer: str
    context: list[str]


@app.get("/health")
def health():
    return {"status": "ok" if pipeline is not None else "starting"}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    try:
        return pipeline.invoke(req.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/stream")
def query_stream(req: QueryRequest):
    try:
        docs = pipeline.retriever.invoke(req.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    context = [doc.page_content for doc in docs]

    def token_stream():
        for piece in generate_stream(req.query, context):
            yield piece

    return StreamingResponse(token_stream(), media_type="text/plain")
