import math

import pytest

from parking_bot.vectorstore import LocalEmbeddings, build_embeddings


@pytest.fixture(scope="module")
def emb():
    return build_embeddings()  # downloads the small ONNX model on first use, cached afterwards


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))


def test_dimension_and_types(emb):
    assert isinstance(emb, LocalEmbeddings)
    q = emb.embed_query("where is the parking?")
    docs = emb.embed_documents(["a", "b"])
    assert len(q) == 384 and len(docs) == 2 and all(isinstance(x, float) for x in q)


def test_semantic_similarity(emb):
    q = emb.embed_query("How much does parking cost per day?")
    near, far = emb.embed_documents(["Daily parking price is 20 euro.", "The tram stops near the museum."])
    assert _cos(q, near) > _cos(q, far)
