"""The embedding service: the function E of the paper (Section 4.1) over gRPC.

Modules:
    encoder  -- the `Encoder` port and its sentence-transformers implementation
    service  -- `EmbedderServicer`, the `filenest.api.embedder.v1` adapter
    server   -- `serve()` and the `filenest-embedder` command

Only `SentenceTransformerEncoder.from_pretrained` imports torch and
sentence-transformers (the `embedder` extra), so everything else here runs
without them.
"""
