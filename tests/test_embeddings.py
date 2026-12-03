import math

import pytest

from rageval.infrastructure.embeddings import HashingEmbedder


def test_dimension_and_unit_norm(embedder):
    vectors = embedder.embed(["hello world", "world hello"])
    assert all(len(vector) == embedder.dimension for vector in vectors)
    for vector in vectors:
        assert math.isclose(
            math.sqrt(sum(value * value for value in vector)), 1.0, abs_tol=1e-9
        )


def test_deterministic_and_case_insensitive(embedder):
    assert embedder.embed(["Hello World"])[0] == embedder.embed(["hello world"])[0]


def test_distinct_texts_produce_distinct_vectors(embedder):
    left = embedder.embed(["alpha beta gamma delta epsilon"])[0]
    right = embedder.embed(["omega sigma tau upsilon phi"])[0]
    assert left != right


def test_empty_text_yields_zero_vector(embedder):
    assert not any(embedder.embed([""])[0])


def test_batch_preserves_order(embedder):
    vectors = embedder.embed(["one", "two", "three"])
    assert vectors[0] == embedder.embed(["one"])[0]
    assert vectors[2] == embedder.embed(["three"])[0]


def test_invalid_dimension():
    with pytest.raises(ValueError):
        HashingEmbedder(0)
