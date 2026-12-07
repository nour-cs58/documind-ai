
import streamlit as st
import tempfile
import os

from rag import create_vector_store, ask_question


# Page configuration
st.set_page_config(
    page_title="DocuMind AI",
    layout="wide"
)


# Initialize session state
if "index" not in st.session_state:
    st.session_state.index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_names" not in st.session_state:
    st.session_state.pdf_names = []


# Sidebar
with st.sidebar:

    st.title("DocuMind AI")

    st.write("Your personal AI study assistant.")

    st.divider()

    st.subheader("Upload your documents")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        st.caption(
            f"{len(uploaded_files)} PDF file(s) selected."
        )

        if st.button("Process PDFs", width="stretch"):

            temp_paths = []

            try:

                with st.spinner("Processing your documents..."):

                    pdf_files = []

                    for uploaded_file in uploaded_files:

                        with tempfile.NamedTemporaryFile(
                            delete=False,
                            suffix=".pdf"
                        ) as temp_file:

                            temp_file.write(
                                uploaded_file.getvalue()
                            )

                            temp_path = temp_file.name
                            temp_paths.append(temp_path)

                        pdf_files.append((
                            temp_path,
                            uploaded_file.name
                        ))

                    index, chunks = create_vector_store(pdf_files)

                    st.session_state.index = index
                    st.session_state.chunks = chunks

                    st.session_state.pdf_names = [
                        uploaded_file.name
                        for uploaded_file in uploaded_files
                    ]

                    st.session_state.messages = []

                st.success("Documents processed successfully.")

            except Exception as e:

                st.error(f"Error processing documents: {e}")

            finally:

                for temp_path in temp_paths:

                    if os.path.exists(temp_path):
                        os.remove(temp_path)

    st.divider()

    # Display uploaded documents
    if st.session_state.pdf_names:

        st.subheader("Current documents")

        for pdf_name in st.session_state.pdf_names:
            st.write(f"- {pdf_name}")

        st.caption(
            f"Total documents: {len(st.session_state.pdf_names)}"
        )

        st.caption(
            f"Total text chunks: {len(st.session_state.chunks)}"
        )

        st.divider()

        # Document selector
        st.subheader("Search in")

        document_options = [
            "All documents"
        ] + st.session_state.pdf_names

        selected_document = st.selectbox(
            "Choose a document",
            document_options
        )

        if selected_document == "All documents":
            selected_documents = None
        else:
            selected_documents = [selected_document]

    else:
        selected_documents = None

    st.divider()

    if st.button("Clear conversation", width="stretch"):

        st.session_state.messages = []

        st.rerun()


# Main page
st.title("DocuMind AI")

st.write(
    "Upload your course materials and ask questions. "
    "Choose a document or search across all your PDFs."
)

st.divider()


# Welcome screen
if st.session_state.index is None:

    st.info(
        "Upload one or more PDFs from the sidebar "
        "and click 'Process PDFs' to get started."
    )

    st.markdown("### What can DocuMind do?")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.write("**Document Processing**")
        st.caption("Extract text from multiple PDF documents.")

    with col2:
        st.write("**Semantic Search**")
        st.caption("Find relevant information using FAISS.")

    with col3:
        st.write("**Conversation Memory**")
        st.caption("Understand follow-up questions.")


# Chat interface
if st.session_state.index is not None:

    st.subheader("Chat with your documents")

    # Show previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                sources = message.get("sources", [])

                if sources:

                    st.markdown("#### Sources")

                    for source in sources:

                        source_title = (
                            f"{source['document']} "
                            f"- Page {source['page']}"
                        )

                        with st.expander(source_title):
                            st.write(source["text"])

    # Receive a new question
    question = st.chat_input(
        "Ask a question about your documents..."
    )

    if question:

        chat_history = st.session_state.messages.copy()

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("DocuMind is thinking..."):

                try:

                    answer, sources = ask_question(
                        question,
                        st.session_state.index,
                        st.session_state.chunks,
                        chat_history,
                        selected_documents
                    )

                    st.markdown(answer)

                    if sources:

                        st.markdown("#### Sources")

                        for source in sources:

                            source_title = (
                                f"{source['document']} "
                                f"- Page {source['page']}"
                            )

                            with st.expander(source_title):
                                st.write(source["text"])

                    else:

                        st.info(
                            "No relevant information was found "
                            "in the selected documents."
                        )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:

                    st.error(f"Something went wrong: {e}")
