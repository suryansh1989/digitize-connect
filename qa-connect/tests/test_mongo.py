"""Tests for src/mongo.py using mocked motor client."""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def _reset_client():
    import src.mongo as mongo_mod
    mongo_mod._client = None
    yield
    mongo_mod._client = None


@pytest.fixture
def mock_collection():
    col = MagicMock()
    col.insert_one = AsyncMock(return_value=MagicMock(inserted_id="log-id"))
    col.count_documents = AsyncMock(return_value=5)

    async def _async_iter(*args, **kwargs):
        for doc in [{"_id": "id1", "question": "Q?", "answer": "A."}]:
            yield doc

    cursor = MagicMock()
    cursor.sort = MagicMock(return_value=cursor)
    cursor.skip = MagicMock(return_value=cursor)
    cursor.limit = MagicMock(return_value=cursor)
    cursor.__aiter__ = _async_iter
    col.find = MagicMock(return_value=cursor)
    return col


@pytest.fixture
def mock_db(mock_collection):
    db = MagicMock()
    db.__getitem__ = MagicMock(return_value=mock_collection)
    db.list_collection_names = AsyncMock(
        return_value=["aos_rfi_qa_logs", "aos_rfi_feedback"]
    )
    return db


@pytest.fixture
def mock_motor_client(mock_db):
    client = MagicMock()
    client.__getitem__ = MagicMock(return_value=mock_db)
    client.admin.command = AsyncMock(return_value={"ok": 1})
    return client


@pytest.mark.asyncio
async def test_log_qa_interaction(mock_motor_client, mock_collection):
    with patch.dict(os.environ, {"MONGO_URL": "mongodb://localhost/RFI"}):
        import src.mongo as mongo_mod
        mongo_mod._client = mock_motor_client

        result = await mongo_mod.log_qa_interaction(
            question="What is RFI?",
            answer="Request for Information.",
            sources=[{"id": "c1", "title": "Doc"}],
            search_mode="hybrid",
            result_count=3,
        )

        assert result["inserted_id"] == "log-id"
        mock_collection.insert_one.assert_awaited_once()
        call_args = mock_collection.insert_one.call_args[0][0]
        assert call_args["question"] == "What is RFI?"
        assert call_args["search_mode"] == "hybrid"


@pytest.mark.asyncio
async def test_list_qa_logs(mock_motor_client, mock_collection):
    with patch.dict(os.environ, {"MONGO_URL": "mongodb://localhost/RFI"}):
        import src.mongo as mongo_mod
        mongo_mod._client = mock_motor_client

        result = await mongo_mod.list_qa_logs(limit=10, skip=0)

        assert result["total"] == 5
        assert result["returned"] == 1
        assert result["logs"][0]["question"] == "Q?"


@pytest.mark.asyncio
async def test_save_feedback(mock_motor_client, mock_collection):
    with patch.dict(os.environ, {"MONGO_URL": "mongodb://localhost/RFI"}):
        import src.mongo as mongo_mod
        mongo_mod._client = mock_motor_client

        result = await mongo_mod.save_feedback(
            content="Good answer",
            resource_type="feedback",
            question="What is RFI?",
        )

        assert result["status"] == "saved"
        assert result["inserted_id"] == "log-id"
        mock_collection.insert_one.assert_awaited_once()


@pytest.mark.asyncio
async def test_test_connection(mock_motor_client, mock_db):
    with patch.dict(os.environ, {"MONGO_URL": "mongodb://localhost/RFI"}):
        import src.mongo as mongo_mod
        mongo_mod._client = mock_motor_client

        result = await mongo_mod.test_connection()

        assert result["status"] == "connected"
        assert result["database"] == "RFI"
        assert "aos_rfi_qa_logs" in result["collections"]


@pytest.mark.asyncio
async def test_missing_mongo_url():
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("MONGO_URL", None)
        import src.mongo as mongo_mod
        mongo_mod._client = None

        with pytest.raises(RuntimeError, match="MONGO_URL"):
            mongo_mod._get_client()
