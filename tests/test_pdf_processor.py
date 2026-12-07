import pytest

from pdf_processor import extract_pages, split_pages


def test_extract_pages_skips_blank_pages(make_pdf):
    path = make_pdf("notes.pdf", ["First page text.", "", "Third page text."])

    pages = extract_pages(path)

    assert [page["page"] for page in pages] == [1, 3]
    assert "First page" in pages[0]["text"]


def test_split_pages_keeps_page_numbers():
    pages = [{"page": 7, "text": "word " * 300}]

    chunks = split_pages(pages)

    assert len(chunks) > 1
    assert all(chunk["page"] == 7 for chunk in chunks)


def test_split_pages_does_not_cut_words():
    text = "photosynthesis chloroplast mitochondria " * 50
    words = set(text.split())

    chunks = split_pages([{"page": 1, "text": text}], chunk_size=100, overlap=20)

    for chunk in chunks:
        for word in chunk["text"].split():
            assert word in words, f"word was cut: {word!r}"


def test_split_pages_respects_chunk_size():
    chunks = split_pages([{"page": 1, "text": "abc " * 1000}], chunk_size=200, overlap=20)

    assert all(len(chunk["text"]) <= 200 for chunk in chunks)


def test_split_pages_covers_all_text():
    text = " ".join(f"w{i}" for i in range(500))

    chunks = split_pages([{"page": 1, "text": text}], chunk_size=120, overlap=30)

    seen = set()
    for chunk in chunks:
        seen.update(chunk["text"].split())
    assert seen == set(text.split())


def test_split_pages_rejects_bad_overlap():
    with pytest.raises(ValueError):
        split_pages([{"page": 1, "text": "hello"}], chunk_size=50, overlap=50)
