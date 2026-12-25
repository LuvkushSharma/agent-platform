"""Tenant-selected vector stores for knowledge indexing and retrieval."""

import asyncio
import ipaddress
import re
import socket
import uuid
from typing import Literal, Protocol
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, Field, field_validator

from agent_platform.api.credential_vault import decrypt_credential, encrypt_credential
from agent_platform.config import settings
from agent_platform.persistence import platform_repository


class VectorStoreInput(BaseModel):
    provider: Literal["qdrant", "pinecone"]
    endpoint: str = Field(min_length=8, max_length=2048)
    index: str = Field(min_length=1, max_length=255)
    api_key: str | None = Field(default=None, repr=False)

    @field_validator("provider")
    @classmethod
    def hosted_uses_pinecone(cls, value: str) -> str:
        if settings.app_env != "local" and value != "pinecone":
            raise ValueError("Hosted Northstar knowledge storage requires Pinecone")
        return value

    @field_validator("endpoint")
    @classmethod
    def validate_endpoint(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        parsed = urlsplit(value)
        local_http = settings.app_env == "local" and parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if parsed.scheme != "https" and not local_http:
            raise ValueError("Use an HTTPS endpoint (localhost HTTP is allowed for local Qdrant)")
        if not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Enter a valid vector store endpoint without embedded credentials")
        return value

    @field_validator("index")
    @classmethod
    def validate_index(cls, value: str) -> str:
        value = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,254}", value):
            raise ValueError("Use letters, numbers, dots, underscores, or hyphens for the index or collection name")
        return value

    @field_validator("api_key")
    @classmethod
    def trim_key(cls, value: str | None) -> str | None:
        return value.strip() if value and value.strip() else None


def get_config(tenant: str) -> dict[str, str] | None:
    row = platform_repository().get_vector_config(tenant)
    if row is None:
        return None
    return {"provider": row["provider"], "endpoint": row["endpoint"], "index": row["index"], "api_key": decrypt_credential(row["api_key_encrypted"])}


def public_config(tenant: str) -> dict[str, object]:
    row = platform_repository().get_vector_config(tenant)
    return {"configured": bool(row), "provider": row["provider"] if row else None, "endpoint": row["endpoint"] if row else None, "index": row["index"] if row else None}


def save_config(tenant: str, config: VectorStoreInput, api_key: str) -> None:
    encrypted = encrypt_credential(api_key)
    platform_repository().save_vector_config(tenant, {"provider": config.provider, "endpoint": config.endpoint, "index": config.index, "api_key_encrypted": encrypted})


class StoreAdapter(Protocol):
    """Provider contract consumed by Knowledge routes and agent tools."""
    @property
    def uses_integrated_embeddings(self) -> bool: ...
    async def check_connection(self) -> None: ...
    async def upsert(self, *, tenant: str, model: str, chunks: list[str], vectors: list[list[float]] | None, document_id: str, source: str) -> None: ...
    async def query(self, *, tenant: str, model: str, vector: list[float] | None, query_text: str, limit: int = 5) -> list[dict[str, object]]: ...
    async def delete_document(self, *, tenant: str, document_id: str) -> None: ...


class HttpStoreAdapter:
    def __init__(self, config: dict[str, str]):
        self.endpoint = config["endpoint"].rstrip("/")
        self.index = config["index"]
        self.api_key = config["api_key"]

    async def _request(self, method: str, url: str, *, headers: dict[str, str], json_body: dict | None = None, timeout: float = 30) -> httpx.Response:
        parsed = urlsplit(url)
        local_host = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if local_host and settings.app_env != "local":
            raise HTTPException(403, "Local vector store endpoints are allowed only in local development")
        if not local_host:
            try:
                addresses = await asyncio.get_running_loop().getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
            except OSError as exc:
                raise HTTPException(422, "The vector store host could not be resolved") from exc
            if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
                raise HTTPException(403, "Vector store endpoints must resolve to a public address")
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            response = await client.request(method, url, headers=headers, json=json_body)
            response.raise_for_status()
            return response


class QdrantAdapter(HttpStoreAdapter):
    uses_integrated_embeddings = False

    def _headers(self) -> dict[str, str]:
        return {"api-key": self.api_key} if self.api_key else {}

    async def check_connection(self) -> None:
        try:
            await self._request("GET", f"{self.endpoint}/collections/{self.index}", headers=self._headers())
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise HTTPException(422, "Qdrant rejected the credentials or endpoint. Check the URL and API key.") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(422, "Could not reach Qdrant. Check the endpoint and try again.") from exc

    async def upsert(self, *, tenant: str, model: str, chunks: list[str], vectors: list[list[float]] | None, document_id: str, source: str) -> None:
        if not vectors:
            raise ValueError("Qdrant requires vectors generated by the configured embedding provider")
        collection = f"{self.endpoint}/collections/{self.index}"
        try:
            async with httpx.AsyncClient(timeout=45) as client:
                response = await client.get(collection, headers=self._headers())
                if response.status_code == 404:
                    response = await client.put(collection, headers=self._headers(), json={"vectors": {"size": len(vectors[0]), "distance": "Cosine"}})
                response.raise_for_status()
                points = [{"id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"northstar:{document_id}:{i}")), "vector": vector, "payload": {"tenant": tenant, "document_id": document_id, "source": source, "chunk": i, "text": chunk, "model": model}} for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))]
                response = await client.put(collection + "/points?wait=true", headers=self._headers(), json={"points": points})
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(502, "Qdrant rejected the index request. Check that the collection dimension matches your embedding model.") from exc

    async def query(self, *, tenant: str, model: str, vector: list[float] | None, query_text: str, limit: int = 5) -> list[dict[str, object]]:
        if vector is None:
            raise ValueError("Qdrant requires a query vector generated by the configured embedding provider")
        response = await self._request("POST", f"{self.endpoint}/collections/{self.index}/points/query", headers=self._headers(), json_body={"query": vector, "limit": limit, "with_payload": True, "filter": {"must": [{"key": "tenant", "match": {"value": tenant}}, {"key": "model", "match": {"value": model}}]}})
        return response.json()["result"]["points"]

    async def delete_document(self, *, tenant: str, document_id: str) -> None:
        await self._request("POST", f"{self.endpoint}/collections/{self.index}/points/delete?wait=true", headers=self._headers(), json_body={"filter": {"must": [{"key": "tenant", "match": {"value": tenant}}, {"key": "document_id", "match": {"value": document_id}}]}})


class PineconeAdapter(HttpStoreAdapter):
    uses_integrated_embeddings = True
    embedding_model = "pinecone/llama-text-embed-v2"

    def _headers(self) -> dict[str, str]:
        return {"Api-Key": self.api_key, "X-Pinecone-Api-Version": "2026-10"}

    async def check_connection(self) -> None:
        try:
            await self._request("POST", f"{self.endpoint}/namespaces/__default__/documents/search", headers=self._headers(), json_body={"top_k": 1, "score_by": [{"type": "embed", "fields": ["chunk_text"], "query": "Northstar connection check"}], "include_fields": ["chunk_text"]}, timeout=15)
        except httpx.HTTPStatusError as exc:
            raise HTTPException(422, "Pinecone rejected the credentials, host, or index schema. Use a document index with integrated embedding on the chunk_text field.") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(422, "Could not reach Pinecone. Check the index host URL and try again.") from exc

    async def upsert(self, *, tenant: str, model: str, chunks: list[str], vectors: list[list[float]] | None, document_id: str, source: str) -> None:
        del vectors, model
        records = [{"_id": f"{document_id}-{i}", "chunk_text": chunk, "document_id": document_id, "source": source, "chunk": i} for i, chunk in enumerate(chunks)]
        for start in range(0, len(records), 96):
            await self._request("POST", f"{self.endpoint}/namespaces/{tenant}/documents/upsert", headers=self._headers(), json_body={"documents": records[start:start + 96]}, timeout=45)

    async def query(self, *, tenant: str, model: str, vector: list[float] | None, query_text: str, limit: int = 5) -> list[dict[str, object]]:
        del vector, model
        response = await self._request("POST", f"{self.endpoint}/namespaces/{tenant}/documents/search", headers=self._headers(), json_body={"top_k": limit, "score_by": [{"type": "embed", "fields": ["chunk_text"], "query": query_text}], "include_fields": ["chunk_text", "document_id", "source", "chunk"]})
        body = response.json()
        result = body.get("result", body)
        hits = result.get("hits", result.get("matches", [])) if isinstance(result, dict) else []
        normalized = []
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            fields = hit.get("fields") if isinstance(hit.get("fields"), dict) else hit
            normalized.append({"id": hit.get("_id", hit.get("id")), "score": hit.get("_score", hit.get("score", 0)), "payload": {"text": fields.get("chunk_text", ""), "document_id": fields.get("document_id"), "source": fields.get("source"), "chunk": fields.get("chunk")}})
        return normalized

    async def delete_document(self, *, tenant: str, document_id: str) -> None:
        await self._request("POST", f"{self.endpoint}/namespaces/{tenant}/documents/delete", headers=self._headers(), json_body={"filter": {"document_id": {"$eq": document_id}}})


def adapter_for(config: dict[str, str]) -> StoreAdapter:
    providers: dict[str, type[HttpStoreAdapter]] = {"qdrant": QdrantAdapter, "pinecone": PineconeAdapter}
    try:
        return providers[config["provider"]](config)
    except KeyError as exc:
        raise HTTPException(422, "Unsupported vector store provider") from exc


async def check_connection(config: dict[str, str]) -> None:
    try:
        await adapter_for(config).check_connection()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(422, "The vector store rejected the credentials or request. Check its endpoint and API key.") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(422, "Could not reach the vector store endpoint. Check the endpoint and try again.") from exc


async def upsert(config: dict[str, str], **kwargs) -> None:
    await adapter_for(config).upsert(**kwargs)


def uses_integrated_embeddings(config: dict[str, str]) -> bool:
    return adapter_for(config).uses_integrated_embeddings


def embedding_model_for(config: dict[str, str], fallback: str | None) -> str | None:
    adapter = adapter_for(config)
    return getattr(adapter, "embedding_model", fallback)


async def query(config: dict[str, str], **kwargs) -> list[dict[str, object]]:
    return await adapter_for(config).query(**kwargs)


async def delete_document(config: dict[str, str], **kwargs) -> None:
    await adapter_for(config).delete_document(**kwargs)


def remove_config(tenant: str) -> None:
    platform_repository().delete_vector_config(tenant)

