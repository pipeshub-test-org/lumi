import hashlib
import math

import pytest
from qdrant_client import QdrantClient

from lumi.config import Settings
from lumi.store import Store


class FakeEmbedder:
    """Bag of words hashed into `dim` buckets: texts that share words get similar vectors. No network."""

    model = "fake"

    def __init__(self, dim: int = 768) -> None:
        self.dimension = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            v = [0.0] * self.dimension
            for word in text.lower().split():
                v[int(hashlib.md5(word.strip(".,?!").encode()).hexdigest(), 16) % self.dimension] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out


@pytest.fixture
def sources_dir(tmp_path):
    hb = tmp_path / "handbook"
    hb.mkdir()
    (hb / "parental-leave.md").write_text(
        "---\ntitle: Parental leave\nurl: https://wiki.lumenfold.example.com/display/HR/Parental+leave\n---\n"
        "# Parental leave\n\nEvery parent gets 20 weeks of paid parental leave.\n\n"
        "## How to apply\n\nTell your manager and People Ops eight weeks before the leave starts.\n")
    (hb / "vpn.md").write_text(
        "---\ntitle: VPN access\nurl: https://wiki.lumenfold.example.com/display/IT/VPN\n---\n"
        "# VPN access\n\nRequest VPN access in the IT portal; it is approved by your manager.\n")
    return tmp_path


@pytest.fixture
def settings(sources_dir):
    return Settings(sources_dir=sources_dir, search_min_score=0.1)


@pytest.fixture
def qdrant():
    return QdrantClient(":memory:")


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def store(qdrant, settings):
    s = Store(qdrant, settings.collection_alias, 768)
    s.ensure()
    return s
