# DocuMind AI

**Your AI-powered PDF study assistant.**

DocuMind AI is a local Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents, ask questions about their content, and receive answers based on the information found in those documents.

The application uses FAISS for document retrieval and a locally running Ollama model to generate answers.

## Features

- Upload multiple PDF documents.
- Extract and process PDF text.
- Split documents into smaller text chunks.
- Convert text into vector embeddings.
- Store and search embeddings using FAISS.
- Ask questions about uploaded documents.
- Compare information across multiple PDFs.
- Select a specific document or search across all uploaded documents.
- Display source document names and page numbers.
- Handle follow-up questions using conversation history.
- Generate answers locally using Ollama.

## Technologies Used

- Python
- Streamlit
- PyMuPDF
- FAISS
- Sentence Transformers
- NumPy
- Ollama
- Qwen 3.5 (4B)

## How It Works

DocuMind AI follows a Retrieval-Augmented Generation (RAG) workflow:

1. **Upload:** The user uploads one or more PDF documents.
2. **Extraction:** PyMuPDF extracts text from the PDFs.
3. **Chunking:** The extracted text is divided into smaller chunks.
4. **Embedding:** Sentence Transformers converts each chunk into a numerical vector.
5. **Indexing:** FAISS stores the vectors for similarity search.
6. **Retrieval:** When the user asks a question, FAISS retrieves relevant chunks.
7. **Generation:** The retrieved information and recent conversation history are sent to the local Ollama model.
8. **Answer:** The model generates an answer based on the retrieved context, with source references.

## Project Structure

```text
documind-ai/
│
├── tests/
│   ├── conftest.py
│   ├── test_pdf.py
│   └── test_rag.py
│
├── app.py
├── rag.py
├── pdf_processor.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/nour-cs58/documind-ai.git
cd documind-ai
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Install Ollama

Download Ollama from:

https://ollama.com/

Pull the required model:

```bash
ollama pull qwen3.5:4b
```

The Sentence Transformers embedding model (`all-MiniLM-L6-v2`) is downloaded automatically the first time it is needed.

### 6. Run the application

```bash
streamlit run app.py
```

## Running Tests

Install pytest:

```bash
python -m pip install pytest
```

Run the automated tests:

```bash
python -m pytest -v
```

## Important Notes

- Ollama must be installed and running locally.
- The application uses local models for answering questions.
- The first run may download the Sentence Transformers embedding model.
- PDF files should contain extractable text. Scanned PDFs requiring OCR are not currently supported.

## Future Improvements

- Improve document retrieval accuracy.
- Support more document formats.
- Improve the user interface.
- Add document management features.

## Author

Developed as a personal AI project to explore Retrieval-Augmented Generation, semantic search, and local language models.