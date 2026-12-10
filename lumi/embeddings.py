"""Text -> vectors, through Tessellate's hosted embedding API (OpenAI-compatible /embeddings)."""

from __future__ import annotations

import logging
import time
from typing import Protocol

import httpx

from lumi.config import Settings

MAX_INPUTS = 64  # Tessellate takes at most 64 texts per request
RETRIES = 5  # on 429 and 5xx; waits 1, 2, 4, 8 s (or Retry-After)
log = logging.getLogger("lumi.embeddings")

# The vector size of each model we can run. The Qdrant collection is created with the model's size, never a
# hard-coded one (SRE-961). Add a model here before switching EMBEDDING_MODEL to it.
MODELS = {
    "bge-base-en-v1.5": 768,
    "bge-large-en-v1.5": 1024,
    "bge-m3": 1024,  # Tessellate's replacement for bge-base-en-v1.5, which they retire on 2026-12-15
}


class Embedder(Protocol):
    model: str

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class TessellateEmbedder:
    def __init__(self, model: str, url: str, api_key: str, http: httpx.Client | None = None) -> None:
        if model not in MODELS:
            raise ValueError(f"unknown EMBEDDING_MODEL {model!r}: add it to lumi.embeddings.MODELS with its vector size")
        self.model = model
        self.http = http or httpx.Client(base_url=url, headers={"Authorization": f"Bearer {api_key}"}, timeout=30)

    @property
    def dimension(self) -> int:
        return MODELS[self.model]

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), MAX_INPUTS):
            r = self._post({"model": self.model, "input": texts[i : i + MAX_INPUTS]})
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            vectors += [d["embedding"] for d in data]
        return vectors

    def _post(self, body: dict, sleep=time.sleep) -> httpx.Response:
        """Tessellate rate-limits per key (429) and has short 5xx blips; the nightly re-index must ride them out."""
        for attempt in range(RETRIES):
            r = self.http.post("/embeddings", json=body)
            if r.status_code != 429 and r.status_code < 500 or attempt == RETRIES - 1:
                r.raise_for_status()
                return r
            wait = float(r.headers.get("Retry-After") or 2**attempt)
            log.warning("Tessellate %d, retrying in %.0fs (attempt %d of %d)", r.status_code, wait, attempt + 1, RETRIES)
            sleep(wait)
        raise AssertionError("unreachable")


def get_embedder(settings: Settings) -> Embedder:
    return TessellateEmbedder(settings.embedding_model, settings.embedding_api_url, settings.embedding_api_key)
