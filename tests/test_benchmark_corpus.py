from rageval.infrastructure.chunking import WordWindowChunker
from benchmarks.corpus import build_corpus, build_labelled_cases


def test_corpus_is_deterministic_and_labelled():
    documents = build_corpus(1000)
    assert len(documents) == 1000
    assert len({document.id for document in documents}) == 1000
    assert all(document.text.strip() for document in documents)
    assert all(
        {"adjective", "noun", "tool", "purpose"} <= document.metadata.keys()
        for document in documents
    )
    assert build_corpus(1000)[7].text == documents[7].text


def test_labelled_cases_cover_three_difficulty_levels():
    documents = build_corpus(1000)
    chunker = WordWindowChunker(size=64, overlap=0)
    cases = build_labelled_cases(documents, chunker, top_k=5)
    known_ids = {
        chunk.id for document in documents for chunk in chunker.split(document)
    }
    assert len(cases) >= 70
    assert all(case.question.strip() for case in cases)
    assert all(case.expected_chunk_ids <= known_ids for case in cases)
    assert any(len(case.expected_chunk_ids) == 1 for case in cases)
    assert any(len(case.expected_chunk_ids) > 1 for case in cases)


def test_labelled_cases_are_repeatable():
    documents = build_corpus(1000)
    chunker = WordWindowChunker(size=64, overlap=0)
    first = build_labelled_cases(documents, chunker, top_k=5)
    second = build_labelled_cases(documents, chunker, top_k=5)
    assert [(case.question, case.expected_chunk_ids) for case in first] == [
        (case.question, case.expected_chunk_ids) for case in second
    ]
