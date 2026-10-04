"""Encoders: the function E that maps inputs into the common vector space.

`Encoder` is the port the gRPC service depends on. `SentenceTransformerEncoder`
implements it over a sentence-transformers model; it receives the loaded model
from its caller, and only `SentenceTransformerEncoder.from_pretrained` imports
sentence-transformers (and with it torch), so nothing else needs them.
"""

import abc
import enum
import threading
from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

TEXT = "text"
"""The text modality: the name of the `text` member of the API's `Content` oneof."""

QUERY_PROMPT = "query"
"""Name of the prompt that instruction-aware models define for search queries."""


class InputKind(enum.Enum):
    """The side of an asymmetric retrieval model that encodes an input."""

    DOCUMENT = "document"
    """Content being indexed, E(f)."""

    QUERY = "query"
    """A search query, E(q)."""


class Encoder(abc.ABC):
    """Maps inputs to L2-normalised vectors of one fixed model and dimension.

    The gRPC server calls `encode_texts` from several worker threads at once,
    so implementations must serialise access to state that is not thread-safe.
    """

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        """Identifier of the model, e.g. a Hugging Face repository id.

        Clients compare it with the model named in the network's genesis file.
        """

    @property
    @abc.abstractmethod
    def dimension(self) -> int:
        """Length of every vector the encoder returns."""

    @property
    @abc.abstractmethod
    def max_input_tokens(self) -> int:
        """Inputs longer than this many tokens are truncated before encoding."""

    @property
    def modalities(self) -> tuple[str, ...]:
        """Content kinds the encoder accepts; every encoder accepts text."""
        return (TEXT,)

    @abc.abstractmethod
    def encode_texts(self, texts: Sequence[str], kind: InputKind) -> npt.NDArray[np.float32]:
        """Encodes `texts` as `kind` inputs.

        Returns a float32 array of shape `(len(texts), dimension)` whose rows
        are L2-normalised and in input order.
        """


class SentenceTransformerModel(Protocol):
    """The part of `sentence_transformers.SentenceTransformer` the encoder uses."""

    @property
    def prompts(self) -> Mapping[str, str]:
        """Named prompts from the model's configuration, prepended to inputs."""

    @property
    def max_seq_length(self) -> int:
        """Token limit; longer inputs are truncated."""

    def get_sentence_embedding_dimension(self) -> int | None:
        """Output dimension, or None if the model cannot tell."""

    def encode(
        self,
        sentences: list[str],
        *,
        prompt_name: str | None,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> npt.ArrayLike:
        """Embeds `sentences`, prepending `prompts[prompt_name]` when given."""


class SentenceTransformerEncoder(Encoder):
    """`Encoder` over a loaded sentence-transformers model.

    Queries are encoded with the model's `"query"` prompt when its
    configuration defines one (instruction-aware models such as
    Qwen/Qwen3-Embedding-0.6B do) and without a named prompt otherwise;
    documents are always encoded without a named prompt, as such models
    expect for the passages being retrieved. (sentence-transformers would
    still apply a `default_prompt_name` from the model's configuration;
    Qwen3-Embedding and the BGE models set none.)

    The model returns raw embeddings, which are cast to float32 and
    L2-normalised here rather than by the model: a model loaded in half
    precision would otherwise normalise in that precision, and the API
    promises unit vectors.

    Calls into the model are serialised with a lock: the model and its
    tokenizer are not safe to use from several threads, and one GPU gains
    nothing from concurrent forward passes.
    """

    def __init__(
        self, model: SentenceTransformerModel, *, model_name: str, batch_size: int
    ) -> None:
        """Wraps `model`, which serves as `model_name`, encoding `batch_size` inputs per pass.

        Raises ValueError if the model does not report its output dimension.
        """
        dimension = model.get_sentence_embedding_dimension()
        if dimension is None:
            raise ValueError(f"{model_name}: the model does not report its embedding dimension")
        self._model = model
        self._model_name = model_name
        self._dimension = dimension
        self._max_input_tokens = model.max_seq_length
        self._batch_size = batch_size
        self._query_prompt = QUERY_PROMPT if QUERY_PROMPT in model.prompts else None
        self._lock = threading.Lock()

    @classmethod
    def from_pretrained(
        cls, name: str, *, device: str | None, max_seq_length: int, batch_size: int
    ) -> "SentenceTransformerEncoder":
        """Loads model `name` (downloading it on first use) onto `device`.

        `device` is a torch device such as "cuda" or "cpu"; None lets
        sentence-transformers pick CUDA when available. Inputs are truncated
        to `max_seq_length` tokens, or to the model's own limit if that is
        lower, since longer inputs exceed what the model was trained on.
        """
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(name, device=device)
        model_limit = model.max_seq_length
        if model_limit is None or max_seq_length < model_limit:
            model.max_seq_length = max_seq_length
        return cls(model, model_name=name, batch_size=batch_size)

    @property
    def model_name(self) -> str:
        """The name the model was loaded as."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """The model's output dimension."""
        return self._dimension

    @property
    def max_input_tokens(self) -> int:
        """The model's `max_seq_length` at construction."""
        return self._max_input_tokens

    def encode_texts(self, texts: Sequence[str], kind: InputKind) -> npt.NDArray[np.float32]:
        """Encodes `texts` in batches of `batch_size`; see the class docstring for prompts.

        Raises RuntimeError if the model produces a zero or non-finite vector,
        which cannot be normalised.
        """
        prompt_name = self._query_prompt if kind is InputKind.QUERY else None
        with self._lock:
            raw = self._model.encode(
                list(texts),
                prompt_name=prompt_name,
                batch_size=self._batch_size,
                normalize_embeddings=False,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return _normalise_rows(np.asarray(raw, dtype=np.float32))


def _normalise_rows(vectors: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Scales every row of `vectors` to unit L2 norm, in float32."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise RuntimeError("the model produced a zero or non-finite embedding")
    return vectors / norms
