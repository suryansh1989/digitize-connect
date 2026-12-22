"""MongoDB client for RFI document registry."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from motor.motor_asyncio import AsyncIOMotorClient

_DB_NAME = "RFI"
_DOC_REGISTRY = "aos_rfi_doc_registry"
_INGESTION_LOGS = "aos_rfi_ingestion_logs"

_client: AsyncIOMotorClient | None = None


def _get_client() -> AsyncIOMotorClient:
    global _client
    if _client is None:
        mongo_url = os.getenv("MONGO_URL", "")
        if not mongo_url:
            raise RuntimeError("MONGO_URL environment variable is required for MongoDB.")
        _client = AsyncIOMotorClient(mongo_url)
    return _client


def _db():
    return _get_client()[_DB_NAME]


async def register_document(
    document_id: str,
    filename: str,
    chunk_count: int,
    page_count: int,
    index_name: str,
    status: str = "indexed",
    source_url: str = "",
    metadata: dict[str, Any] | None = None,
    embedding_model: str = "",
    embedding_dimensions: int = 0,
) -> dict[str, Any]:
    """Upsert document record in aos_rfi_doc_registry."""
    now = datetime.now(timezone.utc)
    doc = {
        "document_id": document_id,
        "filename": filename,
        "status": status,
        "chunk_count": chunk_count,
        "page_count": page_count,
        "index_name": index_name,
        "embedding_model": embedding_model,
        "embedding_dimensions": embedding_dimensions,
        "source_url": source_url,
        "metadata": metadata or {},
        "updated_at": now,
    }
    result = await _db()[_DOC_REGISTRY].update_one(
        {"document_id": document_id},
        {"$set": doc, "$setOnInsert": {"created_at": now}},
        upsert=True,
    )
    doc["_upserted"] = result.upserted_id is not None
    return doc


async def log_ingestion(
    document_id: str,
    filename: str,
    status: str,
    chunks_embedded: int = 0,
    chunks_indexed: int = 0,
    error: str | None = None,
    duration_seconds: float = 0.0,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Insert ingestion job log entry."""
    now = datetime.now(timezone.utc)
    log_entry = {
        "document_id": document_id,
        "filename": filename,
        "status": status,
        "chunks_embedded": chunks_embedded,
        "chunks_indexed": chunks_indexed,
        "error": error,
        "duration_seconds": round(duration_seconds, 2),
        "metadata": metadata or {},
        "created_at": now,
    }
    result = await _db()[_INGESTION_LOGS].insert_one(log_entry)
    return str(result.inserted_id)


async def list_documents(
    status: str = "",
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List documents from registry."""
    query: dict[str, Any] = {}
    if status:
        query["status"] = status
    cursor = _db()[_DOC_REGISTRY].find(
        query, {"_id": 0}
    ).sort("updated_at", -1).limit(min(limit, 200))
    return await cursor.to_list(length=min(limit, 200))


async def get_document(document_id: str) -> dict[str, Any] | None:
    """Get single document from registry."""
    return await _db()[_DOC_REGISTRY].find_one(
        {"document_id": document_id}, {"_id": 0}
    )


async def get_ingestion_logs(
    document_id: str = "",
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Get ingestion logs, optionally filtered by document."""
    query: dict[str, Any] = {}
    if document_id:
        query["document_id"] = document_id
    cursor = _db()[_INGESTION_LOGS].find(
        query, {"_id": 0}
    ).sort("created_at", -1).limit(min(limit, 100))
    return await cursor.to_list(length=min(limit, 100))


async def test_connection() -> dict[str, Any]:
    """Test MongoDB connectivity."""
    try:
        await _get_client().admin.command("ping")
        db = _db()
        collections = await db.list_collection_names()
        return {
            "status": "connected",
            "database": _DB_NAME,
            "collections": collections,
        }
    except Exception as exc:
        return {
            "status": "failed",
            "error": str(exc),
        }
