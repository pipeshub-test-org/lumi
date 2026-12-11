"""Index Lumi's sources: load, chunk, embed, upsert. Only documents that changed since the last run are
re-embedded (by content hash); documents gone from the export are removed from the index.

    python -m lumi.ingest                           # every source, changed documents only (the nightly job)
    python -m lumi.ingest --source runbooks --full  # re-embed every document of one source
"""

from __future__ import annotations

import argparse
import logging
import time

from qdrant_client import models

from lumi import chunking, sources
from lumi.config import SOURCES, Settings
from lumi.embeddings import Embedder, get_embedder
from lumi.store import Store

log = logging.getLogger("lumi.ingest")


def ingest_source(source: str, settings: Settings, store: Store, embedder: Embedder, full: bool = False,
                  collection: str | None = None) -> int:
    """Into `collection` (default: the alias). Returns the number of chunks upserted."""
    docs = sources.load(source, settings.sources_dir)
    indexed = store.hashes(source, collection)
    changed = docs if full else [d for d in docs if indexed.get(d.doc_id) != d.hash]
    gone = sorted(set(indexed) - {d.doc_id for d in docs})
    chunks = [c for doc in changed for c in chunking.chunk(doc)]
    vectors = embedder.embed([c.text for c in chunks])
    points = [models.PointStruct(id=c.id, vector=v, payload=c.payload()) for c, v in zip(chunks, vectors)]
    # A changed document may now have fewer chunks: drop its old ones first.
    store.delete_docs([d.doc_id for d in changed if d.doc_id in indexed] + gone, collection)
    store.upsert(points, settings.upsert_batch_size, settings.upsert_max_bytes, collection)
    log.info("%s: %d of %d docs changed, %d removed, %d chunks upserted", source, len(changed), len(docs),
             len(gone), len(points))
    return len(points)


def main() -> None:
    ap = argparse.ArgumentParser(description="Index Lumi's sources into Qdrant.")
    ap.add_argument("--source", choices=SOURCES, help="only this source (default: all)")
    ap.add_argument("--full", action="store_true", help="re-embed every document, not only the changed ones")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings.from_env()
    store = Store.from_settings(settings)
    store.ensure()
    embedder = get_embedder(settings)
    started = time.monotonic()
    total = sum(ingest_source(s, settings, store, embedder, args.full) for s in ([args.source] if args.source else SOURCES))
    log.info("done: %d chunks upserted in %.0fs", total, time.monotonic() - started)


if __name__ == "__main__":
    main()
