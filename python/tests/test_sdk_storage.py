"""KuboStore against a mocked Kubo RPC API (httpx.MockTransport)."""

from __future__ import annotations

import json

import httpx
import pytest

from filenest.sdk import ServiceError
from filenest.sdk.storage import KuboStore

CID = "bafkreigh2akiscaildcqabsyg3dfr6chu3fgpregiymsck7e7aqa4s52zy"


def store_with(handler) -> KuboStore:
    return KuboStore("http://kubo.test:5001", transport=httpx.MockTransport(handler))


def ndjson(*events: dict) -> str:
    return "".join(json.dumps(event) + "\n" for event in events)


def test_add_posts_multipart_cidv1_and_returns_hash():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        request.read()
        seen.append(request)
        body = ndjson({"Name": "notes.txt", "Bytes": 5}, {"Name": "notes.txt", "Hash": CID})
        return httpx.Response(200, text=body)

    with store_with(handler) as store:
        assert store.add(b"hello", "notes.txt") == CID
    (request,) = seen
    assert request.method == "POST"
    assert request.url.path == "/api/v0/add"
    assert request.url.params["cid-version"] == "1"
    assert request.headers["content-type"].startswith("multipart/form-data")
    assert b'name="file"; filename="notes.txt"' in request.content
    assert b"\r\n\r\nhello\r\n" in request.content


def test_add_without_hash_is_service_error():
    with (
        store_with(lambda request: httpx.Response(200, text=ndjson({"Name": "x"}))) as store,
        pytest.raises(ServiceError, match="no CID"),
    ):
        store.add(b"x", "x")


def test_add_malformed_response_is_service_error():
    with (
        store_with(lambda request: httpx.Response(200, text="not json")) as store,
        pytest.raises(ServiceError, match="malformed"),
    ):
        store.add(b"x", "x")


def test_cat_posts_arg_and_returns_raw_bytes():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/v0/cat"
        assert request.url.params["arg"] == CID
        return httpx.Response(200, content=b"\x00binary\xff")

    with store_with(handler) as store:
        assert store.cat(CID) == b"\x00binary\xff"


def test_error_status_reports_kubo_message():
    def handler(request: httpx.Request) -> httpx.Response:
        error = {"Message": "block was not found locally (offline)", "Code": 0, "Type": "error"}
        return httpx.Response(500, json=error)

    with (
        store_with(handler) as store,
        pytest.raises(
            ServiceError,
            match=r"/api/v0/cat: HTTP 500: block was not found locally \(offline\)",
        ),
    ):
        store.cat(CID)


def test_error_status_without_json_reports_body():
    with (
        store_with(lambda request: httpx.Response(405, text="405 - Method Not Allowed")) as store,
        pytest.raises(ServiceError, match="HTTP 405: 405 - Method Not Allowed"),
    ):
        store.cat(CID)


def test_transport_failure_is_service_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with (
        store_with(handler) as store,
        pytest.raises(
            ServiceError, match=r"IPFS API at http://kubo\.test:5001: connection refused"
        ),
    ):
        store.add(b"x", "x")
