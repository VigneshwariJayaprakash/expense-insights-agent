"""
ChromaDB vector store — ingestion and semantic search over transaction records.
"""

import csv
import os
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

from agent.schemas import Transaction, MerchantCategory, TransactionStatus, TransactionType, Quarter


CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "amex_transactions"
BATCH_SIZE = 500


def get_chroma_client() -> chromadb.Client:
    return chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False),
    )


def get_collection(client: chromadb.Client):
    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.getenv("OPENAI_API_KEY"),
        model_name="text-embedding-3-small",
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def load_transactions_from_csv(csv_path: str) -> list[Transaction]:
    """Load and validate transactions from CSV using Pydantic schemas."""
    transactions = []
    errors = 0

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            try:
                # Coerce types before Pydantic validation
                row["amount_usd"] = float(row["amount_usd"])
                row["is_flagged"] = row["is_flagged"].lower() in ("true", "1", "yes")
                row["merchant_category"] = MerchantCategory(row["merchant_category"])
                row["transaction_type"] = TransactionType(row["transaction_type"])
                row["status"] = TransactionStatus(row["status"])
                row["quarter"] = Quarter(row["quarter"])

                txn = Transaction(**row)
                transactions.append(txn)
            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f"  ⚠️  Row {i} validation error: {e}")

    print(f"✅ Loaded {len(transactions):,} valid transactions ({errors} skipped)")
    return transactions


def ingest_to_chromadb(csv_path: str) -> int:
    """Ingest validated transactions into ChromaDB in batches."""
    print(f"Loading transactions from {csv_path}...")
    transactions = load_transactions_from_csv(csv_path)

    client = get_chroma_client()
    collection = get_collection(client)

    # Check existing
    existing = collection.count()
    if existing > 0:
        print(f"  Collection already has {existing:,} records. Skipping re-ingestion.")
        return existing

    total = 0
    for i in range(0, len(transactions), BATCH_SIZE):
        batch = transactions[i : i + BATCH_SIZE]

        collection.add(
            ids=[t.transaction_id for t in batch],
            documents=[t.to_embedding_text() for t in batch],
            metadatas=[t.to_summary_dict() for t in batch],
        )
        total += len(batch)
        if total % 5000 == 0:
            print(f"  Ingested {total:,} / {len(transactions):,}...")

    print(f"✅ Ingested {total:,} transactions into ChromaDB")
    return total


def semantic_search(
    query: str,
    top_k: int = 10,
    where: Optional[dict] = None,
) -> list[dict]:
    """Run semantic search over ChromaDB transaction store."""
    client = get_chroma_client()
    collection = get_collection(client)

    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "text": doc,
            "metadata": meta,
            "similarity": round(1 - dist, 4),
        })

    return hits
