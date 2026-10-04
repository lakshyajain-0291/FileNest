"""Search use case over the in-memory fakes."""

from __future__ import annotations

import pytest

from filenest.search import Searcher


@pytest.fixture
def searcher(fake_embedder, fake_node) -> Searcher:
    for i, text in enumerate(["alpha", "beta", "gamma"]):
        fake_node.index(f"cid-{i}", fake_embedder.vector(text))
    return Searcher(fake_embedder, fake_node)


def test_query_text_finds_its_document(searcher, fake_embedder, fake_node):
    result = searcher.search("beta")

    assert result.complete
    assert result.matches[0].cid == "cid-1"
    assert result.matches[0].similarity == pytest.approx(1.0)
    assert fake_embedder.queries == ["beta"]
    assert fake_node.searches == [{"threshold": None, "limit": 0, "shrink": ()}]


def test_threshold_and_limit_are_passed_to_the_node(searcher, fake_node):
    result = searcher.search("gamma", threshold=-1.0, limit=2)

    assert len(result.matches) == 2
    assert result.matches[0].cid == "cid-2"
    assert fake_node.searches == [{"threshold": -1.0, "limit": 2, "shrink": ()}]


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_query_is_rejected(searcher, fake_node, text):
    with pytest.raises(ValueError, match="empty query"):
        searcher.search(text)
    assert fake_node.searches == []
