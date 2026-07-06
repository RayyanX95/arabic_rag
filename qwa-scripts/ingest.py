import re  # regex, used to detect Arabic characters and clean text
import unicodedata  # normalizes Arabic Unicode presentation forms

import fitz  # pymupdf; extracts text from PDF files
import numpy as np  # numerical arrays, used for embedding vectors
import pdfplumber
import psycopg2  # PostgreSQL driver, used to store chunks/embeddings in pgvector
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,  # splits text into overlapping chunks
)
from sentence_transformers import (
    SentenceTransformer,  # loads the embedding model and encodes text into vectors
)

# ── Config ──────────────────────────────────────────────
PDF_PATH = "../documents/GoldenIqama.pdf"
DB_CONFIG = {
    "dbname": "arabic_rag_qwa",
    "user": "macbook",
    "password": "",
    "host": "localhost",
    "port": 5432,
}
CHUNK_SIZE = 500  # back to 500 — this doc is proper prose, smaller chunks work better
CHUNK_OVERLAP = 50
EMBED_MODEL = "intfloat/multilingual-e5-large"
# ────────────────────────────────────────────────────────


def extract_text(pdf_path: str) -> str:
    print(f"📄 Extracting text from {pdf_path}...")
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    print(f"✅ Extracted {len(text)} characters from {len(pdf.pages)} pages")
    return text


def fix_rtl_text(text: str) -> str:
    """Fix reversed Arabic text from RTL PDFs."""
    fixed_lines = []
    for line in text.split("\n"):
        words = line.split()
        if not words:
            fixed_lines.append("")
            continue
        # Reverse characters in each word, then reverse word order
        fixed_words = [w[::-1] for w in words]
        fixed_line = " ".join(reversed(fixed_words))
        fixed_lines.append(fixed_line)
    return "\n".join(fixed_lines)


def clean_text(text: str) -> str:
    """Remove noise and normalize Arabic encoding."""
    # Normalize Arabic presentation forms to standard Unicode
    text = unicodedata.normalize("NFKC", text)

    # Remove lines shorter than 20 characters or without Arabic
    lines = text.split("\n")
    clean_lines = [
        line.strip()
        for line in lines
        if len(line.strip()) >= 20 and re.search(r"[\u0600-\u06FF]", line)
    ]
    return "\n".join(clean_lines)


def chunk_text(text: str) -> list[str]:
    """Split text into overlapping chunks."""
    print("✂️  Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", "،", " "],  # Arabic-aware separators
    )
    chunks = splitter.split_text(text)
    print(f"✅ Created {len(chunks)} chunks")
    return chunks


def embed_chunks(chunks: list[str], model) -> list[list[float]]:
    """Embed all chunks using the e5 model."""
    print("🔢 Embedding chunks...")
    # e5 requires 'passage:' prefix for documents
    prefixed = [f"passage: {chunk}" for chunk in chunks]
    embeddings = model.encode(prefixed, show_progress_bar=True)
    print(f"✅ Generated {len(embeddings)} embeddings of size {embeddings.shape[1]}")
    return embeddings.tolist()


def store_in_db(chunks: list[str], embeddings: list, source_file: str):
    """Insert all chunks and embeddings into pgvector."""
    print("💾 Storing in database...")
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    # Clear existing data from this source file
    cur.execute(
        "DELETE FROM goldeniqama_documents WHERE source_file = %s", (source_file,)
    )

    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        cur.execute(
            """
            INSERT INTO goldeniqama_documents 
                (content, embedding, source_file, chunk_index)
            VALUES (%s, %s, %s, %s)
            """,
            (chunk, embedding, source_file, i),
        )

    conn.commit()
    cur.close()
    conn.close()
    print(f"✅ Stored {len(chunks)} chunks in arabic_rag database")


def main():
    print("\n🚀 Starting Arabic RAG ingestion pipeline\n")

    # Step 1 — Extract
    text = extract_text(PDF_PATH)

    text = fix_rtl_text(text)  # ← add this line

    # Step 1b — Clean  ← ADD THIS
    text = clean_text(text)
    print(f"📊 After cleaning: {len(text)} characters remain")
    print(f"\n📝 Cleaned text preview:\n{text[:300]}\n")

    # Step 2 — Chunk
    chunks = chunk_text(text)

    # Preview first chunk
    print(f"\n📝 First chunk preview:\n{chunks[0][:200]}\n")

    # Step 3 — Load embedding model
    print("⏳ Loading embedding model...")
    model = SentenceTransformer(EMBED_MODEL)
    print("✅ Model loaded")

    # Step 4 — Embed
    embeddings = embed_chunks(chunks, model)

    # Step 5 — Store
    store_in_db(chunks, embeddings, "qwaGuide.pdf")

    print("\n🎉 Ingestion complete!")
    print(f"   → {len(chunks)} Arabic chunks now searchable in pgvector")
    print(f"   → Run your query script to test retrieval\n")


if __name__ == "__main__":
    main()
