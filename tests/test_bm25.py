from app.rag.bm25 import BM25, tokenize

DOCS = [
    "Electronics can be returned within 15 days of delivery.",
    "Standard shipping takes 3-5 business days.",
    "Refunds for duplicate charges go back to the original card.",
]
IDS = ["returns", "shipping", "billing"]


def test_tokenize_drops_stopwords_and_lowercases():
    assert tokenize("What is the Return Window?") == ["return", "window"]


def test_exact_term_ranks_matching_chunk_first():
    index = BM25(IDS, DOCS)
    assert index.search("electronics return", top_k=3)[0][0] == "returns"


def test_no_overlap_returns_nothing():
    assert BM25(IDS, DOCS).search("quantum entanglement", top_k=3) == []


def test_top_k_limits_results():
    assert len(BM25(IDS, DOCS).search("days card shipping", top_k=1)) == 1


def test_empty_index_is_safe():
    assert BM25([], []).search("anything", top_k=3) == []
