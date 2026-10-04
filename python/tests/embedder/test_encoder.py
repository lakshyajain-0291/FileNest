"""SentenceTransformerEncoder against stand-ins for sentence-transformers (no downloads)."""

import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

from filenest.embedder.encoder import InputKind, SentenceTransformerEncoder

# The prompts Qwen/Qwen3-Embedding-0.6B declares in config_sentence_transformers.json.
QWEN_PROMPTS = {
    "query": "Instruct: Given a web search query, retrieve relevant passages that answer the query"
    "\nQuery:",
    "document": "",
}


class StubModel:
    """Stands in for a SentenceTransformer: records calls, returns raw float16 rows."""

    def __init__(
        self, prompts: dict[str, str], *, dimension: int | None = 3, max_seq_length: Any = 512
    ) -> None:
        self.prompts = prompts
        self.max_seq_length = max_seq_length
        self.dimension = dimension
        self.calls: list[dict[str, Any]] = []

    def get_sentence_embedding_dimension(self) -> int | None:
        return self.dimension

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
        self.calls.append({"sentences": sentences, **kwargs})
        return np.array([raw_row(s) for s in sentences], dtype=np.float16)


def raw_row(text: str) -> list[float]:
    """The unnormalised embedding StubModel returns for `text`."""
    return [len(text), 2.0, -4.0]


def make_encoder(model: StubModel, batch_size: int = 32) -> SentenceTransformerEncoder:
    return SentenceTransformerEncoder(model, model_name="stub/model", batch_size=batch_size)


def test_queries_use_the_query_prompt_when_the_model_defines_one() -> None:
    model = StubModel(QWEN_PROMPTS)

    make_encoder(model).encode_texts(["what is filenest?"], InputKind.QUERY)

    assert model.calls[0]["prompt_name"] == "query"


def test_queries_use_no_prompt_when_the_model_defines_none() -> None:
    model = StubModel({})

    make_encoder(model).encode_texts(["what is filenest?"], InputKind.QUERY)

    assert model.calls[0]["prompt_name"] is None


def test_documents_never_use_a_prompt() -> None:
    model = StubModel(QWEN_PROMPTS)

    make_encoder(model).encode_texts(["a document"], InputKind.DOCUMENT)

    assert model.calls[0]["prompt_name"] is None


def test_encode_returns_float32_unit_rows_in_input_order() -> None:
    model = StubModel({})
    texts = ["a", "longer text", "mid"]

    got = make_encoder(model, batch_size=2).encode_texts(texts, InputKind.DOCUMENT)

    raw = np.array([raw_row(t) for t in texts], dtype=np.float64)
    want = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    assert got.dtype == np.float32
    assert got.shape == (3, 3)
    np.testing.assert_allclose(got, want, rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(got, axis=1), 1.0, rtol=1e-6)
    assert model.calls == [
        {
            "sentences": texts,
            "prompt_name": None,
            "batch_size": 2,
            "normalize_embeddings": False,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }
    ]


def test_encode_rejects_a_zero_embedding() -> None:
    model = StubModel({})
    encoder = make_encoder(model)
    model.encode = lambda sentences, **kwargs: np.zeros((len(sentences), 3))  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="zero or non-finite"):
        encoder.encode_texts(["x"], InputKind.DOCUMENT)


def test_encode_runs_one_model_call_at_a_time() -> None:
    class SlowModel(StubModel):
        def __init__(self) -> None:
            super().__init__({})
            self.active = 0
            self.most_active = 0
            self.guard = threading.Lock()

        def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray:
            with self.guard:
                self.active += 1
                self.most_active = max(self.most_active, self.active)
            time.sleep(0.02)
            with self.guard:
                self.active -= 1
            return super().encode(sentences, **kwargs)

    model = SlowModel()
    encoder = make_encoder(model)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: encoder.encode_texts([f"t{i}"], InputKind.QUERY), range(4)))

    assert len(model.calls) == 4
    assert model.most_active == 1


def test_metadata_comes_from_the_model() -> None:
    encoder = make_encoder(StubModel(QWEN_PROMPTS, dimension=3, max_seq_length=8192))

    assert encoder.model_name == "stub/model"
    assert encoder.dimension == 3
    assert encoder.max_input_tokens == 8192
    assert encoder.modalities == ("text",)


def test_a_model_without_a_known_dimension_is_rejected() -> None:
    with pytest.raises(ValueError, match="dimension"):
        make_encoder(StubModel({}, dimension=None))


@pytest.mark.parametrize(
    ("model_limit", "requested", "want"),
    [(512, 8192, 512), (32768, 8192, 8192), (None, 8192, 8192)],
    ids=["model limit lower", "request lower", "model without limit"],
)
def test_from_pretrained_loads_the_named_model_and_caps_the_sequence_length(
    monkeypatch: pytest.MonkeyPatch, model_limit: int | None, requested: int, want: int
) -> None:
    loaded: list[Any] = []

    class FakeSentenceTransformer(StubModel):
        def __init__(self, name: str, device: str | None = None) -> None:
            super().__init__(QWEN_PROMPTS, max_seq_length=model_limit)
            self.name = name
            self.device = device
            loaded.append(self)

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    encoder = SentenceTransformerEncoder.from_pretrained(
        "org/model", device="cuda:1", max_seq_length=requested, batch_size=4
    )
    encoder.encode_texts(["q"], InputKind.QUERY)

    [model] = loaded
    assert (model.name, model.device) == ("org/model", "cuda:1")
    assert model.max_seq_length == want
    assert encoder.max_input_tokens == want
    assert encoder.model_name == "org/model"
    assert model.calls[0]["prompt_name"] == "query"
    assert model.calls[0]["batch_size"] == 4
