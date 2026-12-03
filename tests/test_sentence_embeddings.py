import pytest

from rageval.infrastructure.sentence_embeddings import SentenceTransformerEmbedder


class FakeModel:
    def __init__(self):
        self.kwargs = None

    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        self.kwargs = kwargs
        return [
            [1.0, 0.0, 0.0] if "alpha" in text else [0.0, 1.0, 0.0]
            for text in texts
        ]


def test_delegates_to_model_with_normalization():
    model = FakeModel()
    embedder = SentenceTransformerEmbedder(model=model, batch_size=8)
    assert embedder.dimension == 3
    assert embedder.embed(["alpha", "beta"]) == [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    ]
    assert model.kwargs["batch_size"] == 8
    assert model.kwargs["normalize_embeddings"] is True
    assert model.kwargs["show_progress_bar"] is False


def test_empty_batch_skips_model():
    model = FakeModel()
    assert SentenceTransformerEmbedder(model=model).embed([]) == []
    assert model.kwargs is None


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        SentenceTransformerEmbedder(model=FakeModel(), batch_size=0)
