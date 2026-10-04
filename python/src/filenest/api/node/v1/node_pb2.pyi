from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class DeduplicateRequest(_message.Message):
    __slots__ = ("cid",)
    CID_FIELD_NUMBER: _ClassVar[int]
    cid: str
    def __init__(self, cid: _Optional[str] = ...) -> None: ...

class DeduplicateResponse(_message.Message):
    __slots__ = ("duplicate",)
    DUPLICATE_FIELD_NUMBER: _ClassVar[int]
    duplicate: bool
    def __init__(self, duplicate: _Optional[bool] = ...) -> None: ...

class IndexRequest(_message.Message):
    __slots__ = ("cid", "embedding")
    CID_FIELD_NUMBER: _ClassVar[int]
    EMBEDDING_FIELD_NUMBER: _ClassVar[int]
    cid: str
    embedding: _containers.RepeatedScalarFieldContainer[float]
    def __init__(self, cid: _Optional[str] = ..., embedding: _Optional[_Iterable[float]] = ...) -> None: ...

class IndexResponse(_message.Message):
    __slots__ = ("leaf_key",)
    LEAF_KEY_FIELD_NUMBER: _ClassVar[int]
    leaf_key: bytes
    def __init__(self, leaf_key: _Optional[bytes] = ...) -> None: ...

class SearchRequest(_message.Message):
    __slots__ = ("embedding", "threshold", "limit", "shrink")
    EMBEDDING_FIELD_NUMBER: _ClassVar[int]
    THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    SHRINK_FIELD_NUMBER: _ClassVar[int]
    embedding: _containers.RepeatedScalarFieldContainer[float]
    threshold: float
    limit: int
    shrink: _containers.RepeatedScalarFieldContainer[float]
    def __init__(self, embedding: _Optional[_Iterable[float]] = ..., threshold: _Optional[float] = ..., limit: _Optional[int] = ..., shrink: _Optional[_Iterable[float]] = ...) -> None: ...

class SearchResponse(_message.Message):
    __slots__ = ("results", "complete", "failed_branches")
    RESULTS_FIELD_NUMBER: _ClassVar[int]
    COMPLETE_FIELD_NUMBER: _ClassVar[int]
    FAILED_BRANCHES_FIELD_NUMBER: _ClassVar[int]
    results: _containers.RepeatedCompositeFieldContainer[SearchResult]
    complete: bool
    failed_branches: int
    def __init__(self, results: _Optional[_Iterable[_Union[SearchResult, _Mapping]]] = ..., complete: _Optional[bool] = ..., failed_branches: _Optional[int] = ...) -> None: ...

class SearchResult(_message.Message):
    __slots__ = ("cid", "similarity", "origins")
    CID_FIELD_NUMBER: _ClassVar[int]
    SIMILARITY_FIELD_NUMBER: _ClassVar[int]
    ORIGINS_FIELD_NUMBER: _ClassVar[int]
    cid: str
    similarity: float
    origins: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, cid: _Optional[str] = ..., similarity: _Optional[float] = ..., origins: _Optional[_Iterable[str]] = ...) -> None: ...

class GetStatusRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class GetStatusResponse(_message.Message):
    __slots__ = ("peer_id", "connected_peers", "parameters", "root_vectors", "hosted_nodes", "hosted_entries")
    PEER_ID_FIELD_NUMBER: _ClassVar[int]
    CONNECTED_PEERS_FIELD_NUMBER: _ClassVar[int]
    PARAMETERS_FIELD_NUMBER: _ClassVar[int]
    ROOT_VECTORS_FIELD_NUMBER: _ClassVar[int]
    HOSTED_NODES_FIELD_NUMBER: _ClassVar[int]
    HOSTED_ENTRIES_FIELD_NUMBER: _ClassVar[int]
    peer_id: str
    connected_peers: int
    parameters: Parameters
    root_vectors: int
    hosted_nodes: int
    hosted_entries: int
    def __init__(self, peer_id: _Optional[str] = ..., connected_peers: _Optional[int] = ..., parameters: _Optional[_Union[Parameters, _Mapping]] = ..., root_vectors: _Optional[int] = ..., hosted_nodes: _Optional[int] = ..., hosted_entries: _Optional[int] = ...) -> None: ...

class Parameters(_message.Message):
    __slots__ = ("model", "dimension", "max_depth", "alpha", "beta0", "replication", "shrink")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    DIMENSION_FIELD_NUMBER: _ClassVar[int]
    MAX_DEPTH_FIELD_NUMBER: _ClassVar[int]
    ALPHA_FIELD_NUMBER: _ClassVar[int]
    BETA0_FIELD_NUMBER: _ClassVar[int]
    REPLICATION_FIELD_NUMBER: _ClassVar[int]
    SHRINK_FIELD_NUMBER: _ClassVar[int]
    model: str
    dimension: int
    max_depth: int
    alpha: _containers.RepeatedScalarFieldContainer[float]
    beta0: float
    replication: int
    shrink: _containers.RepeatedScalarFieldContainer[float]
    def __init__(self, model: _Optional[str] = ..., dimension: _Optional[int] = ..., max_depth: _Optional[int] = ..., alpha: _Optional[_Iterable[float]] = ..., beta0: _Optional[float] = ..., replication: _Optional[int] = ..., shrink: _Optional[_Iterable[float]] = ...) -> None: ...
