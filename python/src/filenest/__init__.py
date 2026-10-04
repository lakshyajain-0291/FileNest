"""FileNest application layer.

Subpackages:
    api       -- code generated from proto/ (do not edit; scripts/gen-proto.sh)
    embedder  -- the embedding service E (runs on the GPU server)
    sdk       -- typed clients for the node, the embedder and the storage layer
The remaining modules implement the CLI workflows (ingest, search, bootstrap,
calibrate) on top of the sdk.
"""

__version__ = "0.2.0"
