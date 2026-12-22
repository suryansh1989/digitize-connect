"""Datasource service logic for the rfi-qa MCP server.

RAG pipeline: embed question -> hybrid search Azure AI Search -> chat completion via APIM.
"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from src.result_budget import compact, truncate_text
from src.ssl_config import ssl_context

ResponseFormat = Literal["concise", "detailed"]

_TRANSIENT_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}
_MAX_SEARCH_LIMIT = 50
_MAX_CHARS = 16_000
_DEFAULT_SEARCH_TOP = 5
_DEFAULT_CHAT_MAX_TOKENS = 2048


class RfiQaService:
    """RAG-based question answering over Azure AI Search knowledge base."""

    async def test_connection(
        self,
        apim_subscription_key: str,
        entra_tenant_id: str,
        entra_client_id: str,
        entra_client_secret: str,
        search_endpoint: str,
        search_api_key: str,
        entra_scope: str = "",
        embeddings_url: str = "",
        chat_completion_url: str = "",
        search_index_name: str = "rfi-articles",
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Validate APIM (Entra + embeddings + chat) and Azure AI Search connectivity."""
        timeout = self._clamp_int(timeout_seconds, 1, 120, 30)
        sub_key = self._require_non_empty(
            apim_subscription_key, "APIM subscription key is required."
        )
        s_endpoint = self._normalize_endpoint(search_endpoint)
        s_key = self._require_non_empty(search_api_key, "Search API key is required.")
        index = self._require_non_empty(
            search_index_name, "Search index name is required."
        )

        entra_check: dict[str, Any] = {}
        token: str | None = None
        try:
            token = await self._get_entra_token(
                entra_tenant_id, entra_client_id, entra_client_secret, timeout,
                scope=entra_scope,
            )
            entra_check = {"reachable": True, "token_acquired": True}
        except Exception as exc:
            entra_check = {"reachable": False, "error": str(exc)}

        embed_check: dict[str, Any] = {}
        if token and embeddings_url:
            try:
                url = self._resolve_embeddings_url(embeddings_url)
                headers = {
                    "Authorization": f"Bearer {token}",
                    "Ocp-Apim-Subscription-Key": sub_key,
                    "Content-Type": "application/json",
                }
                async with httpx.AsyncClient(timeout=timeout, verify=False) as client:
                    response = await client.post(
                        url, headers=headers, json={"input": ["connectivity test"]},
                    )
                if response.status_code == 200:
                    data = response.json()
                    items = data.get("data", [])
                    dims = len(items[0].get("embedding", [])) if items else 0
                    embed_check = {
                        "reachable": True,
                        "http_status": 200,
                        "model": data.get("model"),
                        "dimensions": dims,
                    }
                else:
                    embed_check = {
                        "reachable": False, "http_status": response.status_code,
                    }
            except Exception as exc:
                embed_check = {"reachable": False, "error": str(exc)}
        elif not embeddings_url:
            embed_check = {"reachable": False, "error": "EMBEDDINGS_URL not configured."}
        else:
            embed_check = {"reachable": False, "error": "Entra token not available."}

        chat_check: dict[str, Any] = {}
        if token and chat_completion_url:
            try:
                url = self._resolve_chat_url(chat_completion_url)
                headers = {
                    "Authorization": f"Bearer {token}",
                    "Ocp-Apim-Subscription-Key": sub_key,
                    "Content-Type": "application/json",
                }
                async with httpx.AsyncClient(timeout=timeout, verify=False) as client:
                    response = await client.post(
                        url,
                        headers=headers,
                        json={
                            "messages": [{"role": "user", "content": "ping"}],
                            "max_tokens": 5,
                        },
                    )
                if response.status_code == 200:
                    data = response.json()
                    chat_check = {
                        "reachable": True,
                        "http_status": 200,
                        "model": data.get("model"),
                    }
                else:
                    chat_check = {
                        "reachable": False, "http_status": response.status_code,
                    }
            except Exception as exc:
                chat_check = {"reachable": False, "error": str(exc)}
        elif not chat_completion_url:
            chat_check = {"reachable": False, "error": "CHAT_COMPLETION_URL not configured."}
        else:
            chat_check = {"reachable": False, "error": "Entra token not available."}

        search_check: dict[str, Any] = {}
        try:
            url = f"{s_endpoint}/indexes/{index}?api-version=2024-07-01"
            headers = {"api-key": s_key, "Accept": "application/json"}
            async with httpx.AsyncClient(timeout=timeout, verify=ssl_context()) as client:
                response = await client.get(url, headers=headers)
            if response.status_code == 200:
                index_def = response.json()
                fields = {f["name"]: f for f in index_def.get("fields", [])}
                vec = fields.get("embedding", {})
                search_check = compact({
                    "reachable": True,
                    "http_status": 200,
                    "index_name": index,
                    "field_count": len(fields),
                    "has_vector_field": "embedding" in fields,
                    "vector_dimensions": vec.get("dimensions"),
                })
            elif response.status_code == 404:
                search_check = {
                    "reachable": True,
                    "http_status": 404,
                    "error": f"Index '{index}' not found.",
                }
            else:
                search_check = {
                    "reachable": False, "http_status": response.status_code,
                }
        except Exception as exc:
            search_check = {"reachable": False, "error": str(exc)}

        all_ok = (
            entra_check.get("reachable") is True
            and embed_check.get("reachable") is True
            and chat_check.get("reachable") is True
            and search_check.get("reachable") is True
        )
        return compact({
            "service": "rfi-qa-pipeline",
            "entra_auth": entra_check,
            "embeddings": embed_check,
            "chat_completion": chat_check,
            "search": search_check,
            "all_ok": all_ok,
        })

    async def search(
        self,
        query: str,
        apim_subscription_key: str,
        entra_tenant_id: str,
        entra_client_id: str,
        entra_client_secret: str,
        search_endpoint: str,
        search_api_key: str,
        entra_scope: str = "",
        embeddings_url: str = "",
        search_index_name: str = "rfi-articles",
        top: int = _DEFAULT_SEARCH_TOP,
        search_mode: str = "hybrid",
        response_format: ResponseFormat = "concise",
        timeout_seconds: int = 60,
    ) -> dict[str, Any]:
        """Hybrid (vector + text) search over Azure AI Search index."""
        q = self._require_non_empty(query, "Search query is required.")
        sub_key = self._require_non_empty(
            apim_subscription_key, "APIM subscription key is required."
        )
        s_endpoint = self._normalize_endpoint(search_endpoint)
        s_key = self._require_non_empty(search_api_key, "Search API key is required.")
        index = self._require_non_empty(
            search_index_name, "Search index name is required."
        )
        bounded_top = self._clamp_int(top, 1, _MAX_SEARCH_LIMIT, _DEFAULT_SEARCH_TOP)
        timeout = self._clamp_int(timeout_seconds, 1, 300, 60)

        token = await self._get_entra_token(
            entra_tenant_id, entra_client_id, entra_client_secret, timeout,
            scope=entra_scope,
        )

        query_vector: list[float] | None = None
        if search_mode in ("hybrid", "vector") and embeddings_url:
            query_vector = await self._get_embedding(
                text=q,
                token=token,
                sub_key=sub_key,
                embeddings_url=embeddings_url,
                timeout=timeout,
            )

        results = await self._search_index(
            query=q,
            query_vector=query_vector,
            search_endpoint=s_endpoint,
            search_api_key=s_key,
            index_name=index,
            top=bounded_top,
            timeout=timeout,
        )

        shaped = self._shape_search_results(results, response_format)
        return compact({
            "query": q,
            "search_mode": "hybrid" if query_vector else "text",
            "total_results": len(shaped),
            "results": shaped,
        })

    async def answer_question(
        self,
        question: str,
        apim_subscription_key: str,
        entra_tenant_id: str,
        entra_client_id: str,
        entra_client_secret: str,
        search_endpoint: str,
        search_api_key: str,
        entra_scope: str = "",
        embeddings_url: str = "",
        chat_completion_url: str = "",
        search_index_name: str = "rfi-articles",
        top: int = _DEFAULT_SEARCH_TOP,
        max_tokens: int = _DEFAULT_CHAT_MAX_TOKENS,
        system_prompt: str = "",
        timeout_seconds: int = 120,
    ) -> dict[str, Any]:
        """RAG: search knowledge base then generate answer via APIM chat completion."""
        q = self._require_non_empty(question, "Question is required.")
        sub_key = self._require_non_empty(
            apim_subscription_key, "APIM subscription key is required."
        )
        chat_url = self._require_non_empty(
            chat_completion_url, "CHAT_COMPLETION_URL is required for answer generation."
        )
        s_endpoint = self._normalize_endpoint(search_endpoint)
        s_key = self._require_non_empty(search_api_key, "Search API key is required.")
        index = self._require_non_empty(
            search_index_name, "Search index name is required."
        )
        bounded_top = self._clamp_int(top, 1, 20, _DEFAULT_SEARCH_TOP)
        bounded_max_tokens = self._clamp_int(max_tokens, 50, 8192, _DEFAULT_CHAT_MAX_TOKENS)
        timeout = self._clamp_int(timeout_seconds, 1, 300, 120)

        token = await self._get_entra_token(
            entra_tenant_id, entra_client_id, entra_client_secret, timeout,
            scope=entra_scope,
        )

        query_vector: list[float] | None = None
        if embeddings_url:
            query_vector = await self._get_embedding(
                text=q,
                token=token,
                sub_key=sub_key,
                embeddings_url=embeddings_url,
                timeout=timeout,
            )

        search_results = await self._search_index(
            query=q,
            query_vector=query_vector,
            search_endpoint=s_endpoint,
            search_api_key=s_key,
            index_name=index,
            top=bounded_top,
            timeout=timeout,
        )

        context = self._build_context(search_results)
        sources = self._extract_sources(search_results)

        answer = await self._chat_completion(
            question=q,
            context=context,
            token=token,
            sub_key=sub_key,
            chat_url=chat_url,
            max_tokens=bounded_max_tokens,
            system_prompt=system_prompt,
            timeout=timeout,
        )

        try:
            from src.mongo import log_qa_interaction
            await log_qa_interaction(
                question=q,
                answer=answer,
                sources=sources,
                search_mode="hybrid" if query_vector else "text",
                result_count=len(search_results),
            )
        except Exception:
            pass

        return compact({
            "question": q,
            "answer": answer,
            "sources": sources,
            "search_mode": "hybrid" if query_vector else "text",
            "results_used": len(search_results),
        })

    async def list_resources(
        self,
        search_endpoint: str,
        search_api_key: str,
        resource_type: str = "documents",
        search_index_name: str = "rfi-articles",
        limit: int = 50,
        skip: int = 0,
        response_format: ResponseFormat = "concise",
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """List documents in Azure AI Search index."""
        s_endpoint = self._normalize_endpoint(search_endpoint)
        s_key = self._require_non_empty(search_api_key, "Search API key is required.")
        index = self._require_non_empty(
            search_index_name, "Search index name is required."
        )
        bounded_limit = self._clamp_int(limit, 1, 100, 50)
        bounded_skip = self._clamp_int(skip, 0, 100_000, 0)
        timeout = self._clamp_int(timeout_seconds, 1, 120, 30)

        url = f"{s_endpoint}/indexes/{index}/docs?api-version=2024-07-01&$top={bounded_limit}&$skip={bounded_skip}&$count=true&search=*"
        headers = {"api-key": s_key, "Accept": "application/json"}

        async with httpx.AsyncClient(timeout=timeout, verify=ssl_context()) as client:
            response = await self._request_with_retry(
                client=client, method="GET", url=url, headers=headers,
            )

        if response.status_code >= 400:
            self._raise_for_search_response(response)

        data = response.json()
        total_count = data.get("@odata.count", 0)
        raw_docs = data.get("value", [])

        docs = []
        for doc in raw_docs:
            shaped = self._shape_document(doc, response_format)
            if shaped:
                docs.append(shaped)

        return compact({
            "resource_type": resource_type,
            "index_name": index,
            "total_count": total_count,
            "returned": len(docs),
            "skip": bounded_skip,
            "documents": docs,
        })

    async def get_resource(
        self,
        resource_id: str,
        search_endpoint: str,
        search_api_key: str,
        search_index_name: str = "rfi-articles",
        response_format: ResponseFormat = "concise",
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Get a specific document from Azure AI Search index by key."""
        doc_key = self._require_non_empty(resource_id, "Resource ID is required.")
        s_endpoint = self._normalize_endpoint(search_endpoint)
        s_key = self._require_non_empty(search_api_key, "Search API key is required.")
        index = self._require_non_empty(
            search_index_name, "Search index name is required."
        )
        timeout = self._clamp_int(timeout_seconds, 1, 120, 30)

        url = f"{s_endpoint}/indexes/{index}/docs('{doc_key}')?api-version=2024-07-01"
        headers = {"api-key": s_key, "Accept": "application/json"}

        async with httpx.AsyncClient(timeout=timeout, verify=ssl_context()) as client:
            response = await self._request_with_retry(
                client=client, method="GET", url=url, headers=headers,
            )

        if response.status_code == 404:
            raise FileNotFoundError(
                f"Document '{doc_key}' not found in index '{index}'."
            )
        if response.status_code >= 400:
            self._raise_for_search_response(response)

        doc = response.json()
        return compact({
            "resource_id": doc_key,
            "index_name": index,
            "document": self._shape_document(doc, response_format),
        })

    async def create_resource(
        self,
        content: str,
        resource_type: str = "feedback",
        question: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Save QA feedback or a note to MongoDB."""
        from src.mongo import save_feedback
        result = await save_feedback(
            content=content,
            resource_type=resource_type,
            question=question,
            metadata=metadata or {},
        )
        return compact(result)

    # ── Private: Entra OAuth ─────────────────────────────────────────

    async def _get_entra_token(
        self,
        tenant_id: str,
        client_id: str,
        client_secret: str,
        timeout: int = 30,
        scope: str = "",
    ) -> str:
        tenant = self._require_non_empty(tenant_id, "Entra tenant ID is required.")
        cid = self._require_non_empty(client_id, "Entra client ID is required.")
        csecret = self._require_non_empty(
            client_secret, "Entra client secret is required."
        )
        resolved_scope = (
            scope.strip() if scope and scope.strip()
            else "https://cognitiveservices.azure.com/.default"
        )
        token_url = (
            f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token"
        )
        data = {
            "grant_type": "client_credentials",
            "client_id": cid,
            "client_secret": csecret,
            "scope": resolved_scope,
        }
        async with httpx.AsyncClient(timeout=timeout, verify=ssl_context()) as client:
            response = await client.post(token_url, data=data)
        if response.status_code != 200:
            detail = ""
            try:
                err = response.json()
                detail = str(
                    err.get("error_description") or err.get("error") or ""
                )
            except ValueError:
                detail = response.text[:300]
            raise PermissionError(
                f"Entra OAuth token acquisition failed "
                f"(HTTP {response.status_code}): {detail}"
            )
        payload = response.json()
        token = str(payload.get("access_token") or "")
        if not token:
            raise PermissionError(
                "Entra OAuth response did not contain an access token."
            )
        return token

    # ── Private: Embeddings ──────────────────────────────────────────

    async def _get_embedding(
        self,
        text: str,
        token: str,
        sub_key: str,
        embeddings_url: str,
        timeout: int = 60,
    ) -> list[float]:
        url = self._resolve_embeddings_url(embeddings_url)
        headers = {
            "Authorization": f"Bearer {token}",
            "Ocp-Apim-Subscription-Key": sub_key,
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=timeout, verify=False) as client:
            response = await self._request_with_retry(
                client=client,
                method="POST",
                url=url,
                headers=headers,
                json_body={"input": [text]},
            )
        if response.status_code != 200:
            self._raise_for_embedding_response(response)
        data = self._json_response(response)
        items = data.get("data", [])
        if not items:
            raise RuntimeError("Embedding API returned no vectors.")
        return items[0].get("embedding", [])

    # ── Private: Azure AI Search ─────────────────────────────────────

    async def _search_index(
        self,
        query: str,
        query_vector: list[float] | None,
        search_endpoint: str,
        search_api_key: str,
        index_name: str,
        top: int = _DEFAULT_SEARCH_TOP,
        timeout: int = 60,
    ) -> list[dict[str, Any]]:
        url = f"{search_endpoint}/indexes/{index_name}/docs/search?api-version=2024-07-01"
        headers = {
            "api-key": search_api_key,
            "Content-Type": "application/json",
        }

        body: dict[str, Any] = {
            "search": query,
            "top": top,
            "queryType": "simple",
            "searchMode": "any",
        }

        if query_vector:
            body["vectorQueries"] = [
                {
                    "kind": "vector",
                    "vector": query_vector,
                    "fields": "embedding",
                    "k": top,
                }
            ]

        async with httpx.AsyncClient(timeout=timeout, verify=ssl_context()) as client:
            response = await self._request_with_retry(
                client=client,
                method="POST",
                url=url,
                headers=headers,
                json_body=body,
            )

        if response.status_code >= 400:
            self._raise_for_search_response(response)

        data = response.json()
        return data.get("value", [])

    # ── Private: Chat Completion ─────────────────────────────────────

    async def _chat_completion(
        self,
        question: str,
        context: str,
        token: str,
        sub_key: str,
        chat_url: str,
        max_tokens: int = _DEFAULT_CHAT_MAX_TOKENS,
        system_prompt: str = "",
        timeout: int = 120,
    ) -> str:
        url = self._resolve_chat_url(chat_url)
        headers = {
            "Authorization": f"Bearer {token}",
            "Ocp-Apim-Subscription-Key": sub_key,
            "Content-Type": "application/json",
        }

        default_system = (
            "You are an RFI knowledge assistant. Answer questions using ONLY the provided context. "
            "If the context does not contain enough information, say so clearly. "
            "Cite source documents when possible. Be concise and accurate."
        )
        sys_prompt = system_prompt.strip() if system_prompt else default_system

        messages = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": f"Context from knowledge base:\n\n{context}\n\nQuestion: {question}",
            },
        ]

        body = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.3,
        }

        async with httpx.AsyncClient(timeout=timeout, verify=False) as client:
            response = await self._request_with_retry(
                client=client,
                method="POST",
                url=url,
                headers=headers,
                json_body=body,
            )

        if response.status_code != 200:
            self._raise_for_chat_response(response)

        data = self._json_response(response)
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("Chat completion returned no choices.")
        message = choices[0].get("message", {})
        return str(message.get("content", ""))

    # ── Private: Result shaping ──────────────────────────────────────

    def _shape_search_results(
        self, results: list[dict[str, Any]], response_format: ResponseFormat,
    ) -> list[dict[str, Any]]:
        shaped = []
        for doc in results:
            entry: dict[str, Any] = {
                "score": doc.get("@search.score"),
            }
            entry["id"] = (
                doc.get("chunk_id") or doc.get("document_id") or doc.get("id")
            )
            entry["title"] = doc.get("title") or doc.get("filename")
            if response_format == "detailed":
                text = doc.get("text") or doc.get("content") or ""
                entry["text"] = truncate_text(text, 2000)
                entry["metadata"] = {
                    k: v for k, v in doc.items()
                    if k not in ("embedding", "@search.score", "text", "content")
                    and not k.startswith("@")
                }
            else:
                text = doc.get("text") or doc.get("content") or ""
                entry["text_preview"] = truncate_text(text, 300)
            shaped.append(compact(entry))
        return shaped

    def _shape_document(
        self, doc: dict[str, Any], response_format: ResponseFormat,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {}
        entry["id"] = (
            doc.get("chunk_id") or doc.get("document_id") or doc.get("id")
        )
        entry["title"] = doc.get("title") or doc.get("filename")
        if response_format == "detailed":
            text = doc.get("text") or doc.get("content") or ""
            entry["text"] = truncate_text(text, 2000)
            entry["metadata"] = {
                k: v for k, v in doc.items()
                if k not in ("embedding", "text", "content")
                and not k.startswith("@")
            }
        else:
            text = doc.get("text") or doc.get("content") or ""
            entry["text_preview"] = truncate_text(text, 200)
        return compact(entry)

    def _build_context(self, results: list[dict[str, Any]]) -> str:
        parts = []
        for i, doc in enumerate(results, 1):
            title = doc.get("title") or doc.get("filename") or f"Source {i}"
            text = doc.get("text") or doc.get("content") or ""
            chunk = truncate_text(text, 3000)
            parts.append(f"[Source {i}: {title}]\n{chunk}")
        return "\n\n---\n\n".join(parts) if parts else "(No relevant documents found.)"

    def _extract_sources(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sources = []
        for doc in results:
            sources.append(compact({
                "id": doc.get("chunk_id") or doc.get("document_id") or doc.get("id"),
                "title": doc.get("title") or doc.get("filename"),
                "score": doc.get("@search.score"),
            }))
        return sources

    # ── Private: URL resolution ──────────────────────────────────────

    def _resolve_embeddings_url(self, embeddings_url: str) -> str:
        url = self._require_non_empty(
            embeddings_url, "Embeddings URL is required."
        ).rstrip("/")
        if "api-version" not in url:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}api-version=2024-02-01"
        return url

    def _resolve_chat_url(self, chat_url: str) -> str:
        url = self._require_non_empty(
            chat_url, "Chat completion URL is required."
        ).rstrip("/")
        if "api-version" not in url:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}api-version=2024-02-01"
        return url

    # ── Private: Error handlers ──────────────────────────────────────

    def _raise_for_embedding_response(self, response: httpx.Response) -> None:
        if response.status_code in {401, 403}:
            raise PermissionError(
                "APIM Azure OpenAI authentication failed; "
                "verify Entra credentials and subscription key."
            )
        if response.status_code == 404:
            raise FileNotFoundError(
                "Embedding deployment not found; "
                "verify the deployment name and APIM endpoint."
            )
        if response.status_code == 429:
            raise RuntimeError(
                "APIM Azure OpenAI rate limit reached; retry later."
            )
        detail = self._extract_error_detail(response)
        suffix = f": {detail}" if detail else "."
        raise RuntimeError(
            f"APIM embedding request failed "
            f"(HTTP {response.status_code}){suffix}"
        )

    def _raise_for_chat_response(self, response: httpx.Response) -> None:
        if response.status_code in {401, 403}:
            raise PermissionError(
                "APIM chat completion authentication failed; "
                "verify Entra credentials and subscription key."
            )
        if response.status_code == 404:
            raise FileNotFoundError(
                "Chat completion deployment not found; "
                "verify the deployment name and APIM endpoint."
            )
        if response.status_code == 429:
            raise RuntimeError(
                "APIM chat completion rate limit reached; retry later."
            )
        detail = self._extract_error_detail(response)
        suffix = f": {detail}" if detail else "."
        raise RuntimeError(
            f"APIM chat completion request failed "
            f"(HTTP {response.status_code}){suffix}"
        )

    def _raise_for_search_response(self, response: httpx.Response) -> None:
        detail = self._extract_error_detail(response)
        suffix = f": {detail}" if detail else "."
        raise RuntimeError(
            f"Azure AI Search request failed "
            f"(HTTP {response.status_code}){suffix}"
        )

    def _extract_error_detail(self, response: httpx.Response) -> str:
        try:
            payload = response.json()
            error = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error, dict):
                return str(error.get("message") or "")
        except ValueError:
            return response.text[:300]
        return ""

    # ── Private: HTTP retry ──────────────────────────────────────────

    async def _request_with_retry(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        headers: dict[str, str],
        content: bytes | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        last_response: httpx.Response | None = None
        last_error: Exception | None = None

        for attempt in range(4):
            try:
                response = await client.request(
                    method,
                    url,
                    headers=headers,
                    content=content,
                    json=json_body,
                )
                last_response = response
                if response.status_code not in _TRANSIENT_HTTP_STATUSES:
                    return response
            except httpx.RequestError as exc:
                last_error = exc

            if attempt < 3:
                await asyncio.sleep(min(0.75 * (2**attempt), 4.0))

        if last_response is not None:
            return last_response
        raise ConnectionError(
            "Service is unreachable; verify the endpoint URL and network access."
        ) from last_error

    # ── Private: Utilities ───────────────────────────────────────────

    def _json_response(self, response: httpx.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise ValueError("Service returned invalid JSON.") from exc
        if not isinstance(payload, dict):
            raise ValueError("Service returned an unexpected response.")
        return payload

    def _normalize_endpoint(self, endpoint: str) -> str:
        normalized = self._require_non_empty(
            endpoint, "Endpoint URL is required."
        ).rstrip("/")
        parsed = urlparse(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Endpoint URL is invalid; provide the HTTPS endpoint URL.")
        return normalized

    def _require_non_empty(self, value: str, message: str) -> str:
        if value is None:
            raise ValueError(message)
        text = str(value).strip()
        if not text:
            raise ValueError(message)
        return text

    def _clamp_int(
        self, value: Any, minimum: int, maximum: int, default: int
    ) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return max(minimum, min(maximum, parsed))

    def _encode_cursor(self, state: dict[str, Any]) -> str:
        raw = json.dumps(compact(state), separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    def _decode_cursor(self, cursor: str) -> dict[str, Any]:
        if not cursor:
            return {}
        try:
            padded = cursor + "=" * (-len(cursor) % 4)
            decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
            payload = json.loads(decoded.decode("utf-8"))
            return payload if isinstance(payload, dict) else {}
        except (ValueError, json.JSONDecodeError):
            raise ValueError(
                "Cursor is invalid; omit it or use the next_cursor from the previous response."
            )


service = RfiQaService()
