"""Bootstrap tool: derive a network's genesis file from a corpus C_0.

The genesis file fixes what every peer must agree on before the first
insertion: the embedding model, the creation-threshold schedule and the
initial depth-1 tagging vectors T_1 (paper Sections 4.2 and 4.4).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from google.protobuf import json_format  # type: ignore[import-untyped]

from filenest.api.genesis.v1 import genesis_pb2
from filenest.extract import ExtractorRegistry, UnsupportedContentError

_KMEANS_RESTARTS = 10
"""k-means++ restarts; the best of several initialisations avoids a poor T_1
from one unlucky seed, and the bootstrap runs once per network."""


def read_corpus(directory: Path, extractor: ExtractorRegistry) -> list[str]:
    """Return the text of every file below ``directory`` that ``extractor``
    supports, in path order (so the corpus, and hence T_1, is reproducible).
    Other files are ignored; a supported file that cannot be extracted is an
    error, since silently shrinking C_0 would skew T_1 and alpha_1."""
    if not directory.is_dir():
        raise ValueError(f"corpus {directory} is not a directory")
    files = sorted(
        path for path in directory.rglob("*") if path.is_file() and extractor.supports(path)
    )
    if not files:
        raise ValueError(f"corpus {directory} contains no supported files")
    texts = []
    for path in files:
        try:
            texts.append(extractor.extract(path, path.read_bytes()))
        except UnsupportedContentError as err:
            raise UnsupportedContentError(f"{path}: {err}") from err
    return texts


def build_genesis(
    embeddings: npt.ArrayLike,
    *,
    k: int,
    eta: float,
    beta0: float,
    max_depth: int,
    replication: int,
    model: str,
) -> genesis_pb2.Genesis:
    """Build the genesis of a network from the embeddings ``(n, dim)`` of its
    bootstrap corpus.

    T_1 is the result of spherical k-means with ``k`` clusters: k-means over
    the L2-normalised embeddings with the centroids renormalised, each root
    carrying its cluster size as initial count. ``alpha1`` is the empirical
    ``eta``-quantile (inverse empirical CDF) of each embedding's angle to its
    nearest root, so a fraction ``eta`` of content like the corpus joins an
    existing root and only unlike content creates a new one (paper Section
    4.4). ``beta0`` is the provisioned query radius in radians, the creation
    threshold at depth ``max_depth``; the schedule needs
    ``0 < beta0 < alpha1 < pi``. ``model`` is the embedding model's name as
    reported by the embedding service. Raises ``ValueError`` with the
    parameter to change when the inputs admit no valid genesis.
    """
    vectors = _unit_rows(np.asarray(embeddings, dtype=np.float64))
    n, dimension = vectors.shape
    if not 1 <= k <= n:
        raise ValueError(f"k = {k} roots need 1 <= k <= {n}, the number of corpus embeddings")
    if not 0 < eta <= 1:
        raise ValueError(f"eta = {eta}, want 0 < eta <= 1")
    if not 0 < beta0 < math.pi:
        raise ValueError(f"beta0 = {beta0} rad, want 0 < beta0 < pi")
    if max_depth < 1:
        raise ValueError(f"max depth {max_depth}, want >= 1")
    if replication < 1:
        raise ValueError(f"replication {replication}, want >= 1")
    if not model:
        raise ValueError("model name is empty")

    roots, counts = _spherical_kmeans(vectors, k)
    alpha1 = _root_threshold(vectors, roots, eta)
    if alpha1 <= beta0:
        raise ValueError(
            f"alpha1 = {math.degrees(alpha1):.2f} deg (the {eta} quantile of the corpus' "
            f"angles to their nearest root) must exceed beta0 = {math.degrees(beta0):.2f} deg: "
            "lower beta0, or widen the depth-1 regions by raising eta or lowering k"
        )
    if alpha1 >= math.pi:
        raise ValueError(
            f"alpha1 = {math.degrees(alpha1):.2f} deg must be below 180 deg: the corpus has "
            "embeddings opposite every root; raise k or lower eta"
        )
    return genesis_pb2.Genesis(
        model=genesis_pb2.EmbeddingModel(name=model, dimension=dimension),
        hierarchy=genesis_pb2.HierarchyParameters(max_depth=max_depth, alpha1=alpha1, beta0=beta0),
        replication=replication,
        roots=[
            genesis_pb2.RootVector(vector=root.tolist(), count=int(count))
            for root, count in zip(roots, counts, strict=True)
        ],
    )


def genesis_json(genesis: genesis_pb2.Genesis) -> str:
    """Serialise ``genesis`` with the canonical protobuf JSON mapping, the
    format filenestd loads."""
    text: str = json_format.MessageToJson(genesis)
    return text + "\n"


def _unit_rows(matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Validate an embedding matrix and L2-normalise its rows."""
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"embeddings of shape {matrix.shape}, want (n, dim) with n, dim >= 1")
    if not np.isfinite(matrix).all():
        raise ValueError("embeddings contain NaN or infinite components")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("embeddings contain a zero vector")
    unit: npt.NDArray[np.float64] = matrix / norms
    return unit


def _spherical_kmeans(
    vectors: npt.NDArray[np.float64], k: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """Cluster unit vectors into ``k`` groups; return the renormalised
    centroids as float32 (the precision peers route on) and the cluster
    sizes."""
    try:
        from sklearn.cluster import KMeans
    except ImportError as err:
        raise ImportError(
            "the bootstrap tool needs scikit-learn: pip install 'filenest[bootstrap]'"
        ) from err
    kmeans: Any = KMeans(n_clusters=k, n_init=_KMEANS_RESTARTS, random_state=0).fit(vectors)
    counts: npt.NDArray[np.int64] = np.bincount(kmeans.labels_, minlength=k).astype(np.int64)
    if (counts == 0).any():
        raise ValueError(
            f"k = {k} exceeds the number of distinct corpus embeddings "
            f"({int((counts == 0).sum())} clusters are empty); lower k"
        )
    centers = np.asarray(kmeans.cluster_centers_, dtype=np.float64)
    norms = np.linalg.norm(centers, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("a cluster's mean is the zero vector; choose a different k")
    roots: npt.NDArray[np.float32] = (centers / norms).astype(np.float32)
    return roots, counts


def _root_threshold(
    vectors: npt.NDArray[np.float64], roots: npt.NDArray[np.float32], eta: float
) -> float:
    """alpha_1 = Q_eta({min_t phi(e, t) : e in C_0}), with phi measured
    against the stored float32 roots as peers measure it."""
    roots64 = roots.astype(np.float64)
    cosines = (vectors @ roots64.T) / np.linalg.norm(roots64, axis=1)
    nearest = np.arccos(np.clip(cosines, -1.0, 1.0)).min(axis=1)
    return float(np.quantile(nearest, eta, method="inverted_cdf"))
