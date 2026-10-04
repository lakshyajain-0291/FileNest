from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Genesis(_message.Message):
    __slots__ = ("model", "hierarchy", "replication", "roots")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    HIERARCHY_FIELD_NUMBER: _ClassVar[int]
    REPLICATION_FIELD_NUMBER: _ClassVar[int]
    ROOTS_FIELD_NUMBER: _ClassVar[int]
    model: EmbeddingModel
    hierarchy: HierarchyParameters
    replication: int
    roots: _containers.RepeatedCompositeFieldContainer[RootVector]
    def __init__(self, model: _Optional[_Union[EmbeddingModel, _Mapping]] = ..., hierarchy: _Optional[_Union[HierarchyParameters, _Mapping]] = ..., replication: _Optional[int] = ..., roots: _Optional[_Iterable[_Union[RootVector, _Mapping]]] = ...) -> None: ...

class EmbeddingModel(_message.Message):
    __slots__ = ("name", "dimension")
    NAME_FIELD_NUMBER: _ClassVar[int]
    DIMENSION_FIELD_NUMBER: _ClassVar[int]
    name: str
    dimension: int
    def __init__(self, name: _Optional[str] = ..., dimension: _Optional[int] = ...) -> None: ...

class HierarchyParameters(_message.Message):
    __slots__ = ("max_depth", "alpha1", "beta0")
    MAX_DEPTH_FIELD_NUMBER: _ClassVar[int]
    ALPHA1_FIELD_NUMBER: _ClassVar[int]
    BETA0_FIELD_NUMBER: _ClassVar[int]
    max_depth: int
    alpha1: float
    beta0: float
    def __init__(self, max_depth: _Optional[int] = ..., alpha1: _Optional[float] = ..., beta0: _Optional[float] = ...) -> None: ...

class RootVector(_message.Message):
    __slots__ = ("vector", "count")
    VECTOR_FIELD_NUMBER: _ClassVar[int]
    COUNT_FIELD_NUMBER: _ClassVar[int]
    vector: _containers.RepeatedScalarFieldContainer[float]
    count: int
    def __init__(self, vector: _Optional[_Iterable[float]] = ..., count: _Optional[int] = ...) -> None: ...
