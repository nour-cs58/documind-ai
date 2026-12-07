import pymupdf


def extract_pages(pdf_path):
    """Return a list of {"page": number, "text": text} for pages that have text."""
    pages = []

    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text()

            if text.strip():
                pages.append({
                    "page": page_number,
                    "text": text
                })

    return pages


def split_pages(pages, chunk_size=500, overlap=50):
    """Split each page into chunks of about chunk_size characters.

    Chunks end at a space when possible, so words are not cut in half.
    Neighbouring chunks share about `overlap` characters of context.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []

    for page in pages:
        text = " ".join(page["text"].split())  # tidy up line breaks and extra spaces
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            # Move the end back to the last space so we don't cut a word
            if end < len(text):
                last_space = text.rfind(" ", start, end)
                if last_space > start:
                    end = last_space

            chunk = text[start:end].strip()

            if chunk:
                chunks.append({
                    "text": chunk,
                    "page": page["page"]
                })

            if end >= len(text):
                break

            # Start the next chunk a little earlier (overlap), at a word start
            next_start = max(end - overlap, start + 1)
            space = text.find(" ", next_start, end)
            start = space + 1 if space != -1 else end

    return chunks
