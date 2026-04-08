"""
FastAPI service — production-ready endpoints with logging and monitoring.
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from agent.langgraph_agent import run_agent
from agent.schemas import AgentQuery, AgentResponse
from agent.vector_store import ingest_to_chromadb, get_chroma_client, get_collection


# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("expense-insights")


# ─── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: ingest transactions if ChromaDB is empty."""
    logger.info("Starting Expense Insights Agent API...")
    csv_path = os.getenv("TRANSACTIONS_CSV", "data/transactions.csv")
    if Path(csv_path).exists():
        try:
            ingest_to_chromadb(csv_path)
            logger.info("Vector store ready.")
        except Exception as e:
            logger.warning(f"Could not ingest transactions: {e}")
    else:
        logger.warning(f"CSV not found at {csv_path} — run scripts/generate_transactions.py first")
    yield
    logger.info("Shutting down...")


# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Expense Insights Agent",
    description="Agentic AI over Amex financial transaction data — LangGraph + ChromaDB + FastAPI",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Middleware ────────────────────────────────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    logger.info(
        f"{request.method} {request.url.path} → {response.status_code} [{elapsed:.1f}ms]"
    )
    return response


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health", tags=["ops"])
async def health():
    try:
        client = get_chroma_client()
        collection = get_collection(client)
        count = collection.count()
        return {"status": "ok", "vector_store_records": count}
    except Exception as e:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "degraded", "error": str(e)},
        )


@app.post("/query", response_model=AgentResponse, tags=["agent"])
async def query_agent(query: AgentQuery):
    """
    Submit a natural language question to the Expense Insights Agent.

    Examples:
    - "Which merchant categories are trending up this month?"
    - "Flag any unusual spend patterns in Q2"
    - "What's the top expense category for account AMEX-1234?"
    """
    logger.info(f"Query received: '{query.question[:80]}...'")
    try:
        start = time.perf_counter()
        response = run_agent(query)
        elapsed = (time.perf_counter() - start) * 1000
        logger.info(f"Agent responded in {elapsed:.1f}ms via tool: {response.tool_used}")
        return response
    except Exception as e:
        logger.error(f"Agent error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", tags=["ops"])
async def get_stats():
    """Return basic stats about the loaded transaction dataset."""
    try:
        client = get_chroma_client()
        collection = get_collection(client)
        count = collection.count()
        return {
            "total_transactions": count,
            "collection": collection.name,
            "status": "ready" if count > 0 else "empty",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
