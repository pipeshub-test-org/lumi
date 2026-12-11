"""Settings, read once from the environment (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

# Each source is a folder of Markdown files under SOURCES_DIR, exported nightly from the wiki (handbook: HR space,
# runbooks: SRE space, it-help: IT space) or, for service-catalog, generated from the service registry.
SOURCES = ("handbook", "runbooks", "it-help", "service-catalog")


@dataclass(frozen=True)
class Settings:
    embedding_model: str = "bge-base-en-v1.5"
    embedding_api_url: str = "https://api.tessellate.example/v1"
    embedding_api_key: str = ""
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    # Lumi reads and writes through this alias; it points at a versioned collection (lumi_chunks_v1, ...).
    collection_alias: str = "lumi_chunks"
    # Points per Qdrant upsert request, and a cap on the request's size: Qdrant refuses a body over 32 MB, and a full
    # import of a big source would send thousands of points in one request. 256 points of 768 floats is about 3 MB.
    upsert_batch_size: int = 256
    upsert_max_bytes: int = 16 * 1024 * 1024
    sources_dir: Path = Path("/var/lib/lumi/sources")
    search_top_k: int = 5
    search_min_score: float = 0.55
    slack_bot_token: str = ""
    slack_signing_secret: str = ""

    @classmethod
    def from_env(cls) -> Settings:
        """Each field from its upper-case environment variable, converted to the default's type."""
        values = {}
        for f in fields(cls):
            raw = os.environ.get(f.name.upper())
            if raw is not None:
                values[f.name] = type(f.default)(raw)
        return cls(**values)
