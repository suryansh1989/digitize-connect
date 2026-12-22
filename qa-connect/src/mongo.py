"""MongoDB client for QA interaction logging and feedback storage."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from motor.motor_asyncio import AsyncIOMotorClient

_DB_NAME = "RFI"
_QA_LOGS_COLLECTION = "aos_rfi_qa_logs"
_FEEDBACK_COLLECTION = "aos_rfi_feedback"

_client: AsyncIOMotorClient | None = None


def _get_client() -> AsyncIOMotorClient:
    global _client
    if _client is None:
        url = os.getenv("MONGO_URL", "")
        if not url:
            raise RuntimeError("MONGO_URL environment variable is not set.")
        _client = AsyncIOMotorClient(url)
    return _client


def _db():
    return _get_client()[_DB_NAME]


async def test_connection() -> dict[str, Any]:
    client = _get_client()
    await client.admin.command("ping")
    db = client[_DB_NAME]
    collections = await db.list_collection_names()
    return {
        "status": "connected",
        "database": _DB_NAME,
        "collections": collections,
    }


async def log_qa_interaction(
    question: str,
    answer: str,
    sources: list[dict[str, Any]],
    search_mode: str = "hybrid",
    result_count: int = 0,
) -> dict[str, Any]:
    db = _db()
    doc = {
        "question": question,
        "answer": answer,
        "sources": sources,
        "search_mode": search_mode,
        "result_count": result_count,
        "created_at": datetime.now(timezone.utc),
    }
    result = await db[_QA_LOGS_COLLECTION].insert_one(doc)
    return {"inserted_id": str(result.inserted_id)}


async def list_qa_logs(
    limit: int = 20,
    skip: int = 0,
) -> dict[str, Any]:
    db = _db()
    cursor = (
        db[_QA_LOGS_COLLECTION]
        .find({}, {"embedding": 0})
        .sort("created_at", -1)
        .skip(skip)
        .limit(limit)
    )
    docs = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        docs.append(doc)
    total = await db[_QA_LOGS_COLLECTION].count_documents({})
    return {
        "total": total,
        "returned": len(docs),
        "skip": skip,
        "logs": docs,
    }


async def save_feedback(
    content: str,
    resource_type: str = "feedback",
    question: str = "",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    db = _db()
    doc = {
        "content": content,
        "resource_type": resource_type,
        "question": question,
        "metadata": metadata or {},
        "created_at": datetime.now(timezone.utc),
    }
    result = await db[_FEEDBACK_COLLECTION].insert_one(doc)
    return {
        "status": "saved",
        "inserted_id": str(result.inserted_id),
        "resource_type": resource_type,
    }
