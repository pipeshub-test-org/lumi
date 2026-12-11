"""Everything Lumi does with Qdrant, in one class.

Lumi reads and writes through an alias (COLLECTION_ALIAS, `lumi_chunks`) that points at a versioned collection
(`lumi_chunks_v1`, `lumi_chunks_v2`, ...). `python -m lumi.migrate` builds the next version and moves the alias.
"""

from __future__ import annotations

import json
import re

from qdrant_client import QdrantClient, models

from lumi.config import Settings

VECTOR_SIZE = 768  # bge-base-en-v1.5


def _match(key: str, values: list[str]) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key=key, match=models.MatchAny(any=values))])


def batches(points: list[models.PointStruct], max_points: int, max_bytes: int) -> list[list[models.PointStruct]]:
    """Consecutive batches of at most max_points points and about max_bytes of JSON each (Qdrant's request limit)."""
    out: list[list[models.PointStruct]] = []
    size = 0
    for p in points:
        n = len(json.dumps(p.model_dump(mode="json"))) + 1
        if not out or len(out[-1]) >= max_points or size + n > max_bytes:
            out.append([])
            size = 0
        out[-1].append(p)
        size += n
    return out


class Store:
    def __init__(self, qdrant: QdrantClient, alias: str) -> None:
        self.qdrant = qdrant
        self.alias = alias

    @classmethod
    def from_settings(cls, settings: Settings) -> Store:
        return cls(QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=2),
                   settings.collection_alias)

    def live(self) -> str | None:
        """The collection the alias points at, or None."""
        return next((a.collection_name for a in self.qdrant.get_aliases().aliases if a.alias_name == self.alias), None)

    def ensure(self) -> str:
        """The collection the alias points at. On an empty Qdrant, creates `<alias>_v1` and the alias."""
        live = self.live()
        if live is None:
            live = self.next_version()
            self.create(live)
            self.point_alias(live)
        return live

    def next_version(self) -> str:
        pattern = re.compile(rf"{re.escape(self.alias)}_v(\d+)")
        versions = [int(m.group(1)) for c in self.qdrant.get_collections().collections if (m := pattern.fullmatch(c.name))]
        return f"{self.alias}_v{max(versions, default=0) + 1}"

    def create(self, name: str) -> None:
        self.qdrant.create_collection(name, vectors_config=models.VectorParams(size=VECTOR_SIZE,
                                                                               distance=models.Distance.COSINE))
        for field in ("source", "doc_id"):
            self.qdrant.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)

    def point_alias(self, name: str) -> None:
        """Point the alias at `name` in one atomic step. The collection it pointed at before is left as it is."""
        ops: list = [models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=name,
                                                                                alias_name=self.alias))]
        if self.live():
            ops.insert(0, models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=self.alias)))
        self.qdrant.update_collection_aliases(change_aliases_operations=ops)

    def count(self, collection: str | None = None) -> int:
        return self.qdrant.count(collection or self.alias, exact=True).count

    def hashes(self, source: str, collection: str | None = None) -> dict[str, str]:
        """doc_id -> content hash of every document of `source`."""
        out: dict[str, str] = {}
        offset = None
        while True:
            points, offset = self.qdrant.scroll(collection or self.alias, scroll_filter=_match("source", [source]),
                                                limit=1000, offset=offset, with_payload=["doc_id", "hash"],
                                                with_vectors=False)
            out.update((p.payload["doc_id"], p.payload.get("hash", "")) for p in points)
            if offset is None:
                return out

    def delete_docs(self, doc_ids: list[str], collection: str | None = None) -> None:
        if doc_ids:
            self.qdrant.delete(collection or self.alias,
                               points_selector=models.FilterSelector(filter=_match("doc_id", doc_ids)), wait=True)

    def upsert(self, points: list[models.PointStruct], batch_size: int, max_bytes: int,
               collection: str | None = None) -> None:
        for batch in batches(points, batch_size, max_bytes):
            self.qdrant.upsert(collection or self.alias, points=batch, wait=True)

    def search(self, vector: list[float], top_k: int, min_score: float) -> list[models.ScoredPoint]:
        return self.qdrant.query_points(self.alias, query=vector, limit=top_k, score_threshold=min_score,
                                        with_payload=True).points
