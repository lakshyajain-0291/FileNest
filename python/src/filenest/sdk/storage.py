"""Storage layer: content-addressed object store (paper Section 3, CID(f))."""

from __future__ import annotations

import json
from types import TracebackType
from typing import Any, Protocol

import httpx

from filenest.sdk import ServiceError


class ContentStore(Protocol):
    """Port to a content-addressed store. FileNest indexes CIDs only; the
    bytes live in the store and are fetched from it by CID."""

    def add(self, data: bytes, name: str) -> str:
        """Store ``data`` (``name`` is informational) and return its CID."""
        ...

    def cat(self, cid: str) -> bytes:
        """Return the content with ``cid``."""
        ...


class KuboStore:
    """``ContentStore`` backed by an IPFS Kubo daemon's RPC API.

    Kubo's RPC accepts POST only. Content is added as CIDv1 (which also
    selects raw leaves) and pinned (Kubo's default), so the local node keeps
    serving what this peer introduced. A context manager that closes its
    HTTP connection pool on exit.
    """

    def __init__(
        self,
        api_url: str,
        *,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._api_url = api_url
        self._http = httpx.Client(base_url=api_url, timeout=timeout, transport=transport)

    def add(self, data: bytes, name: str) -> str:
        """``POST /api/v0/add?cid-version=1`` with the content as a multipart
        file. The response streams one JSON object per line; the object that
        carries ``Hash`` names the CID (progress objects, when present, have
        none)."""
        response = self._post(
            "/api/v0/add",
            params={"cid-version": "1"},
            files={"file": (name, data, "application/octet-stream")},
        )
        try:
            events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
            hashes = [str(event["Hash"]) for event in events if event.get("Hash")]
        except (ValueError, AttributeError) as err:
            raise ServiceError(f"IPFS API at {self._api_url}: malformed add response") from err
        if not hashes:
            raise ServiceError(f"IPFS API at {self._api_url}: add returned no CID")
        return hashes[-1]

    def cat(self, cid: str) -> bytes:
        """``POST /api/v0/cat?arg=<cid>``; the body is the raw content."""
        return self._post("/api/v0/cat", params={"arg": cid}).content

    def close(self) -> None:
        """Close the HTTP connection pool."""
        self._http.close()

    def __enter__(self) -> KuboStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _post(self, path: str, **kwargs: Any) -> httpx.Response:
        """POST to the RPC API, mapping transport failures and error statuses
        (Kubo answers errors with a JSON body ``{"Message": ...}``) to
        ``ServiceError``."""
        try:
            response = self._http.post(path, **kwargs)
        except httpx.HTTPError as err:
            raise ServiceError(f"IPFS API at {self._api_url}: {err}") from err
        if response.is_success:
            return response
        try:
            message = str(response.json()["Message"])
        except (ValueError, KeyError, TypeError):
            message = response.text.strip() or response.reason_phrase
        raise ServiceError(
            f"IPFS API at {self._api_url}: {path}: HTTP {response.status_code}: {message}"
        )
