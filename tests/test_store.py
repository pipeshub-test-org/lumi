from lumi.ingest import ingest_source
from lumi.migrate import migrate
from lumi.search import search


def test_fresh_qdrant_gets_v1_behind_the_alias(store):
    assert store.live() == "lumi_chunks_v1"
    assert store.ensure() == "lumi_chunks_v1"


def test_migrate_builds_v2_and_keeps_v1(settings, store, embedder):
    ingest_source("handbook", settings, store, embedder)
    assert migrate(settings, store, embedder) == "lumi_chunks_v2"
    assert store.live() == "lumi_chunks_v2"
    assert store.count("lumi_chunks_v1") == 3  # kept for rollback
    assert search("parental leave", settings, store, embedder)[0]["title"] == "Parental leave"


def test_a_model_with_another_size_is_refused(store):
    import pytest
    from lumi.store import DimensionMismatch, Store
    with pytest.raises(DimensionMismatch, match="lumi.migrate"):
        Store(store.qdrant, store.alias, 1024).ensure()


def test_migrate_to_a_1024_d_model(settings, store, embedder):
    from conftest import FakeEmbedder
    from lumi.store import Store
    ingest_source("handbook", settings, store, embedder)
    bigger = FakeEmbedder(dim=1024)
    big_store = Store(store.qdrant, store.alias, 1024)
    assert migrate(settings, big_store, bigger) == "lumi_chunks_v2"
    assert big_store.ensure() == "lumi_chunks_v2"
    assert store.count("lumi_chunks_v1") == 3  # kept for rollback
    assert search("parental leave", settings, big_store, bigger)[0]["title"] == "Parental leave"
