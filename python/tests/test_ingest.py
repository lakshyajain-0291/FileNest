"""Ingest use case over the in-memory fakes."""

from __future__ import annotations

import numpy as np
import pytest

from filenest.extract import UnsupportedContentError, default_registry
from filenest.ingest import Ingestor, IngestResult, IngestStatus


@pytest.fixture
def ingestor(fake_store, fake_embedder, fake_node) -> Ingestor:
    return Ingestor(fake_store, fake_embedder, fake_node, default_registry())


def test_new_file_is_stored_embedded_and_indexed(
    tmp_path, ingestor, fake_store, fake_embedder, fake_node
):
    path = tmp_path / "notes.txt"
    path.write_text("distributed hash tables", encoding="utf-8")

    result = ingestor.add(path)

    cid = next(iter(fake_store.objects))
    assert result == IngestResult(path=path, cid=cid, status=IngestStatus.INDEXED)
    assert fake_store.objects[cid] == path.read_bytes()
    assert fake_store.added == ["notes.txt"]
    assert fake_node.deduplicated == [cid]
    assert fake_embedder.documents == ["distributed hash tables"]
    np.testing.assert_array_equal(
        fake_node.entries[cid], fake_embedder.vector("distributed hash tables")
    )


def test_duplicate_is_neither_embedded_nor_indexed(tmp_path, ingestor, fake_embedder, fake_node):
    first = tmp_path / "a.md"
    second = tmp_path / "copy.md"
    first.write_bytes(b"# same content")
    second.write_bytes(b"# same content")
    ingestor.add(first)
    fake_embedder.documents.clear()

    result = ingestor.add(second)

    assert result.status is IngestStatus.DUPLICATE
    assert result.cid in fake_node.entries
    assert fake_embedder.documents == []
    assert len(fake_node.entries) == 1


@pytest.mark.parametrize(("name", "data"), [("paper.pdf", b"%PDF-1.7"), ("bad.txt", b"\xff\xfe")])
def test_unsupported_content_fails_before_upload(
    tmp_path, ingestor, fake_store, fake_embedder, fake_node, name, data
):
    path = tmp_path / name
    path.write_bytes(data)

    with pytest.raises(UnsupportedContentError):
        ingestor.add(path)

    assert fake_store.added == []
    assert fake_node.deduplicated == []
    assert fake_embedder.documents == []


def test_missing_file_raises_os_error(tmp_path, ingestor, fake_store):
    with pytest.raises(OSError):
        ingestor.add(tmp_path / "absent.txt")
    assert fake_store.added == []
