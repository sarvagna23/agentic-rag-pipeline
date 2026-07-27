import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from src.agents.pipeline import run_query
from src.kafka.ingest import ingest_document, ingest_sample_documents
from src.utils.pinecone_client import get_or_create_index

load_dotenv()

app = FastAPI(
    title="Agentic RAG Pipeline",
    description="LangGraph multi-agent RAG with LLM-as-a-judge evaluation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str


class IngestRequest(BaseModel):
    text: str
    source: str = "manual"


@app.get("/health")
def health():
    return {"status": "ok", "service": "agentic-rag-pipeline"}


@app.post("/query")
def query(request: QueryRequest):
    """Run a query through the full RAG pipeline with LLM-as-a-judge."""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    result = run_query(request.query)
    return result


@app.post("/ingest")
def ingest(request: IngestRequest):
    """Ingest a document into Pinecone."""
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    result = ingest_document(request.text, request.source)
    return result


@app.post("/ingest/samples")
def ingest_samples():
    """Ingest sample documents for testing."""
    results = ingest_sample_documents()
    return {"message": "Sample documents ingested", "results": results}


@app.get("/index/stats")
def index_stats():
    """Get Pinecone index statistics."""
    index = get_or_create_index()
    stats = index.describe_index_stats()
    return {
        "total_vectors": stats.total_vector_count,
        "dimension": stats.dimension,
    }