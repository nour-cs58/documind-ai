import os
from functools import lru_cache

import requests
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from pdf_processor import extract_pages, split_pages


# -----------------------------
# Configuration
# -----------------------------

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# You can change these without editing code, e.g. OLLAMA_MODEL=llama3.2 streamlit run app.py
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load the embedding model once, the first time it is needed."""
    return SentenceTransformer(EMBEDDING_MODEL)


# -----------------------------
# Create vector store
# -----------------------------

def create_vector_store(pdf_files):

    all_chunks = []

    for pdf_path, pdf_name in pdf_files:

        pages = extract_pages(pdf_path)
        chunks = split_pages(pages)

        for chunk in chunks:
            chunk["document"] = pdf_name

        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError("No readable text was found in the uploaded PDFs.")

    texts = [chunk["text"] for chunk in all_chunks]

    embeddings = get_embedding_model().encode(
        texts,
        convert_to_numpy=True
    )

    embeddings = np.array(embeddings).astype("float32")

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return index, all_chunks


# -----------------------------
# Search relevant chunks
# -----------------------------

def search_documents(
    question,
    index,
    chunks,
    selected_documents=None,
    chunks_per_document=3
):

    question_embedding = get_embedding_model().encode(
        [question],
        convert_to_numpy=True
    )

    question_embedding = np.array(
        question_embedding
    ).astype("float32")

    # Search all indexed chunks
    distances, results = index.search(
        question_embedding,
        len(chunks)
    )

    # Group results by document
    document_results = {}

    for i, distance in zip(results[0], distances[0]):

        if i < 0:
            continue

        chunk = chunks[i]
        document_name = chunk["document"]

        # Filter selected documents
        if (
            selected_documents is not None
            and document_name not in selected_documents
        ):
            continue

        if document_name not in document_results:
            document_results[document_name] = []

        document_results[document_name].append(
            (distance, chunk)
        )

    # Keep the closest chunks from each document
    relevant_chunks = []

    for document_name, document_chunks in document_results.items():

        document_chunks.sort(
            key=lambda item: item[0]
        )

        relevant_chunks.extend(
            document_chunks[:chunks_per_document]
        )

    # Sort all selected chunks by relevance
    relevant_chunks.sort(
        key=lambda item: item[0]
    )

    return [chunk for distance, chunk in relevant_chunks]


# -----------------------------
# Ask a question
# -----------------------------

def ask_question(
    question,
    index,
    chunks,
    chat_history=None,
    selected_documents=None
):

    if chat_history is None:
        chat_history = []

    # Search with the new question first. For follow-ups like "explain that more",
    # also search with the previous user question added, and merge the results.
    # (We leave out the assistant's long answers: they drag the search toward old topics.)
    relevant_chunks = search_documents(
        question,
        index,
        chunks,
        selected_documents
    )

    previous_questions = [
        message["content"]
        for message in chat_history
        if message["role"] == "user"
    ]

    if previous_questions:
        follow_up_chunks = search_documents(
            previous_questions[-1] + "\n" + question,
            index,
            chunks,
            selected_documents
        )

        for chunk in follow_up_chunks:
            if chunk not in relevant_chunks:
                relevant_chunks.append(chunk)

    if not relevant_chunks:
        return (
            "I couldn't find relevant information in the selected documents.",
            []
        )

    # Build context and sources
    context_parts = []
    sources = []
    seen_sources = set()

    for chunk in relevant_chunks:

        document_name = chunk["document"]
        page_number = chunk["page"]
        chunk_text = chunk["text"]

        context_parts.append(
            f"[Document: {document_name}, Page: {page_number}]\n"
            f"{chunk_text}"
        )

        source_key = (document_name, page_number)

        if source_key not in seen_sources:

            sources.append({
                "document": document_name,
                "page": page_number,
                "text": chunk_text
            })

            seen_sources.add(source_key)

    context = "\n\n".join(context_parts)

    # Build prompt
    prompt = f"""
You are DocuMind AI, an assistant that answers questions
using the user's uploaded PDF documents.

Use only the information provided in the CONTEXT.

If the question asks you to compare documents:
- Compare information from the different documents when available.
- Explain similarities and differences.
- Mention which document supports each important point.
- Do not pretend that a document contains information that is not in the context.

If the answer is not available in the context, say:
"I couldn't find this information in the uploaded documents."

CONTEXT:
{context}

QUESTION:
{question}

Give a clear and organized answer.
"""

    # Give the model the last few messages so follow-up questions make sense
    recent_history = [
        {"role": message["role"], "content": message["content"]}
        for message in chat_history[-6:]
    ]

    # Send request to Ollama
    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "messages": recent_history + [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        answer = response.json()["message"]["content"]

        return answer, sources

    except requests.exceptions.ConnectionError:

        return (
            "Could not connect to Ollama. Make sure Ollama is running.",
            sources
        )

    except requests.exceptions.Timeout:

        return (
            "Ollama took too long to respond. Please try again.",
            sources
        )

    except requests.exceptions.RequestException as error:

        return (
            f"An error occurred while contacting Ollama: {error}",
            sources
        )
