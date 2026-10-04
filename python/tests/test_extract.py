"""Suffix-based text extraction."""

from __future__ import annotations

from pathlib import PurePath

import pytest

from filenest.extract import ExtractorRegistry, UnsupportedContentError, default_registry


@pytest.fixture
def registry() -> ExtractorRegistry:
    return default_registry()


@pytest.mark.parametrize("name", ["a.txt", "b.md", "C.TXT", "dir/d.Md"])
def test_text_formats_are_supported(registry, name):
    assert registry.supports(PurePath(name))
    assert registry.extract(PurePath(name), "héllo\n".encode()) == "héllo\n"


def test_byte_order_mark_is_dropped(registry):
    assert registry.extract(PurePath("a.txt"), b"\xef\xbb\xbfhi") == "hi"


@pytest.mark.parametrize("name", ["a.pdf", "Makefile", "archive.tar.gz"])
def test_other_suffixes_are_unsupported(registry, name):
    assert not registry.supports(PurePath(name))
    with pytest.raises(
        UnsupportedContentError, match=r"unsupported file type .*supported: \.md, \.txt"
    ):
        registry.extract(PurePath(name), b"data")


def test_invalid_utf8_is_unsupported(registry):
    with pytest.raises(UnsupportedContentError, match="not UTF-8"):
        registry.extract(PurePath("a.txt"), b"\xff\xfe\x00")


@pytest.mark.parametrize("data", [b"", b" \n\t "])
def test_blank_text_is_unsupported(registry, data):
    with pytest.raises(UnsupportedContentError, match="no text"):
        registry.extract(PurePath("a.md"), data)


def test_custom_registry_matches_suffix_case_insensitively():
    registry = ExtractorRegistry({".CSV": lambda data: data.decode().replace(",", " ")})
    assert registry.extract(PurePath("t.csv"), b"a,b") == "a b"
