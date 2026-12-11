"""Process-wide settings and clients, built on first use."""

from __future__ import annotations

from functools import cache

from lumi.config import Settings
from lumi.embeddings import Embedder, get_embedder
from lumi.store import Store


@cache
def settings() -> Settings:
    return Settings.from_env()


@cache
def store() -> Store:
    return Store.from_settings(settings(), embedder().dimension)


@cache
def embedder() -> Embedder:
    return get_embedder(settings())
