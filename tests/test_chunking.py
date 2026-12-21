from app.rag.chunking import make_chunks, split_text


def test_short_text_is_one_chunk():
    assert split_text("one short rule", chunk_size=700, overlap=120) == ["one short rule"]


def test_empty_text_gives_no_chunks():
    assert split_text("   \n  ", chunk_size=700, overlap=120) == []


def test_long_text_is_split_and_overlaps():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = split_text(text, chunk_size=300, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    # the tail of one chunk reappears at the start of the next
    assert chunks[0].split()[-1] in chunks[1]


def test_large_overlap_does_not_loop_forever():
    text = "alpha beta gamma delta " * 100
    assert split_text(text, chunk_size=100, overlap=500)


def test_make_chunks_ids_are_stable():
    chunks = make_chunks("a b c", source="faq.txt")
    assert chunks[0].chunk_id == "faq.txt::chunk-0"
