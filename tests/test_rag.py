import pytest
import requests

import rag

BIOLOGY = (
    "Mitochondria produce ATP through cellular respiration using glucose and oxygen. " * 6
)
HISTORY = (
    "The French Revolution began in 1789 with the storming of the Bastille in Paris. " * 6
)


@pytest.fixture
def store(make_pdf):
    bio = make_pdf("bio.pdf", [BIOLOGY])
    hist = make_pdf("hist.pdf", [HISTORY])
    return rag.create_vector_store([(bio, "bio.pdf"), (hist, "hist.pdf")])


class FakeOllamaResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": "mock answer"}}


@pytest.fixture
def fake_ollama(monkeypatch):
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append(json)
        return FakeOllamaResponse()

    monkeypatch.setattr(rag.requests, "post", fake_post)
    return calls


def test_create_vector_store_indexes_every_chunk(store):
    index, chunks = store

    assert index.ntotal == len(chunks) > 0
    assert {chunk["document"] for chunk in chunks} == {"bio.pdf", "hist.pdf"}


def test_create_vector_store_rejects_pdf_without_text(make_pdf):
    empty = make_pdf("empty.pdf", [""])

    with pytest.raises(ValueError):
        rag.create_vector_store([(empty, "empty.pdf")])


def test_search_finds_the_right_document(store):
    index, chunks = store

    results = rag.search_documents("When did the French Revolution begin?", index, chunks)

    assert results[0]["document"] == "hist.pdf"


def test_search_respects_selected_document(store):
    index, chunks = store

    results = rag.search_documents(
        "French Revolution", index, chunks, selected_documents=["bio.pdf"]
    )

    assert results
    assert {chunk["document"] for chunk in results} == {"bio.pdf"}


def test_ask_question_returns_answer_and_sources(store, fake_ollama):
    index, chunks = store

    answer, sources = rag.ask_question("What do mitochondria produce?", index, chunks)

    assert answer == "mock answer"
    assert sources[0]["document"] == "bio.pdf"
    assert sources[0]["page"] == 1


def test_follow_up_sends_history_to_model(store, fake_ollama):
    index, chunks = store
    history = [
        {"role": "user", "content": "What do mitochondria produce?"},
        {"role": "assistant", "content": "They produce ATP.", "sources": []},
    ]

    rag.ask_question("How do they do it?", index, chunks, history)

    messages = fake_ollama[0]["messages"]
    assert messages[0] == {"role": "user", "content": "What do mitochondria produce?"}
    assert messages[1] == {"role": "assistant", "content": "They produce ATP."}
    assert "How do they do it?" in messages[-1]["content"]


def test_old_answers_do_not_hijack_a_new_topic(store, fake_ollama):
    index, chunks = store
    history = [
        {"role": "user", "content": "Tell me about the French Revolution"},
        {"role": "assistant", "content": "It began in 1789 with the Bastille in Paris. " * 5},
    ]

    _, sources = rag.ask_question("What do mitochondria produce?", index, chunks, history)

    assert sources[0]["document"] == "bio.pdf"


def test_friendly_message_when_ollama_is_not_running(store, monkeypatch):
    index, chunks = store

    def refuse(*args, **kwargs):
        raise requests.exceptions.ConnectionError()

    monkeypatch.setattr(rag.requests, "post", refuse)

    answer, sources = rag.ask_question("ATP?", index, chunks)

    assert "Make sure Ollama is running" in answer
    assert sources
