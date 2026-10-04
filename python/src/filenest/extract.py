"""Text extraction: the input of the embedding function E for a file."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import PurePath

Extractor = Callable[[bytes], str]
"""Turns a file's bytes into the text that is embedded; raises
``UnsupportedContentError`` when it cannot."""


class UnsupportedContentError(ValueError):
    """The file cannot be turned into text for embedding."""


def decode_text(data: bytes) -> str:
    """Extractor for plain-text formats: strict UTF-8 (a byte-order mark is
    dropped). Empty or whitespace-only text is rejected because it has no
    meaningful embedding and the embedding service refuses empty input."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as err:
        raise UnsupportedContentError(f"not UTF-8 text: {err}") from err
    if not text.strip():
        raise UnsupportedContentError("no text to embed")
    return text


class ExtractorRegistry:
    """Maps file suffixes (case-insensitive) to extractors.

    Extraction happens before anything is stored or indexed, so a file the
    registry cannot handle never reaches IPFS or the network.
    """

    def __init__(self, extractors: Mapping[str, Extractor]) -> None:
        self._extractors = {suffix.lower(): extractor for suffix, extractor in extractors.items()}

    def supports(self, path: PurePath) -> bool:
        """Report whether files named like ``path`` have an extractor."""
        return path.suffix.lower() in self._extractors

    def extract(self, path: PurePath, data: bytes) -> str:
        """Return the text of ``data``, the content of the file at ``path``
        (only its suffix is used)."""
        extractor = self._extractors.get(path.suffix.lower())
        if extractor is None:
            raise UnsupportedContentError(
                f"unsupported file type {path.suffix or 'without suffix'}; "
                f"supported: {', '.join(sorted(self._extractors))}"
            )
        return extractor(data)


def default_registry() -> ExtractorRegistry:
    """The formats FileNest indexes today: plain text and Markdown."""
    return ExtractorRegistry({".txt": decode_text, ".md": decode_text})
