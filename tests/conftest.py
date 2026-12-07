import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pymupdf
import pytest

# Let the tests import app files (rag.py, pdf_processor.py) from the project folder
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rag  # noqa: E402


class FakeEmbeddingModel:
    """A tiny, fast stand-in for SentenceTransformer.

    It turns text into a vector by counting words, so texts that share
    words end up close together. Good enough to test our search logic
    without downloading a real model.
    """

    def encode(self, texts, convert_to_numpy=True, **kwargs):
        vectors = np.zeros((len(texts), 256), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                slot = int(hashlib.md5(word.encode()).hexdigest(), 16) % 256
                vectors[row, slot] += 1
            norm = np.linalg.norm(vectors[row])
            if norm:
                vectors[row] /= norm
        return vectors


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(rag, "get_embedding_model", lambda: FakeEmbeddingModel())


def _make_pdf(path, page_texts):
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10)
    document.save(path)
    document.close()
    return str(path)


@pytest.fixture
def make_pdf(tmp_path):
    def factory(name, page_texts):
        return _make_pdf(tmp_path / name, page_texts)
    return factory
