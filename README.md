# DocuMind AI

**A local AI-powered study assistant that lets you chat with your PDF documents.**

DocuMind AI is a Retrieval-Augmented Generation (RAG) application that helps students understand, explore, and compare their course materials using artificial intelligence.

Instead of searching through long PDF files manually, users can upload their documents and ask questions about their content. The application retrieves relevant information and generates answers using a locally running language model through Ollama.

## Features

- **Multiple PDF Uploads:** Upload and work with several PDF documents.
- **Document Selection:** Ask questions about all uploaded documents or select a specific document.
- **Question Answering:** Ask natural-language questions about your course materials.
- **Document Comparison:** Compare information from multiple documents.
- **Source References:** Display the document name and page number where relevant information was found.
- **Conversation History:** Ask follow-up questions while maintaining conversational context.
- **Local AI Processing:** Use Ollama to generate answers locally.

## Technologies Used

- **Python** – Main programming language.
- **Streamlit** – Web application interface.
- **PyMuPDF** – PDF text extraction.
- **FAISS** – Vector similarity search and document retrieval.
- **Sentence Transformers** – Text embeddings.
- **NumPy** – Numerical operations.
- **Requests** – Communication with Ollama.
- **Ollama** – Local language model execution.
- **Qwen 3.5 (4B)** – Language model used for answer generation.

## How It Works

DocuMind AI follows a Retrieval-Augmented Generation (RAG) workflow:

1. **PDF Upload:** The user uploads one or more PDF documents.
2. **Text Extraction:** PyMuPDF extracts text from the uploaded PDFs.
3. **Text Chunking:** The extracted text is divided into smaller chunks while preserving page information.
4. **Embedding Generation:** Sentence Transformers converts the text chunks into numerical vectors.
5. **Vector Storage:** FAISS stores and indexes the vectors for efficient similarity search.
6. **Information Retrieval:** When a user asks a question, the application retrieves the most relevant chunks.
7. **Answer Generation:** The retrieved information is sent to the local language model through Ollama.
8. **Source Display:** The application displays the answer along with the document and page references.

## Project Structure

```text
documind-ai/
│
├── tests/
│   ├── conftest.py
│   ├── test_pdf_processor.py
│   └── test_rag.py
│
├── app.py
├── pdf_processor.py
├── rag.py
├── requirements.txt
├── README.md
└── .gitignore
```

### Main Files

- `app.py`: Streamlit application interface.
- `pdf_processor.py`: PDF text extraction and text chunking.
- `rag.py`: Embedding generation, FAISS retrieval, and answer generation.
- `requirements.txt`: Python project dependencies.
- `tests/`: Automated tests for PDF processing and RAG functionality.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/nour-cs58/documind-ai.git
cd documind-ai
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Install and Run Ollama

Download Ollama from:

https://ollama.com/

Pull the model:

```bash
ollama pull qwen3.5:4b
```

Make sure Ollama is running before using the application.

The embedding model `all-MiniLM-L6-v2` is downloaded automatically when needed.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Running Tests

To run the automated tests:

```bash
python -m pip install pytest
python -m pytest -v
```

The tests use mocked embedding and language-model components to test application logic without requiring actual AI model inference.

## Limitations

- The application currently supports PDF documents.
- Scanned PDFs containing images rather than selectable text are not supported because OCR is not implemented.
- Answer quality depends on the relevance of retrieved information and the language model.
- Ollama must be installed and running to generate answers.

## Future Improvements

- Improve retrieval accuracy.
- Add support for more document formats.
- Add OCR support for scanned documents.
- Improve document management.
- Enhance the user interface.

## Author

**Nour Elhouda Kerdja**

AI and Machine Learning Student

GitHub: https://github.com/nour-cs58

---

*DocuMind AI – Making studying and exploring documents easier with local AI.*