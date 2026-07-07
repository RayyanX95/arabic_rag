import psycopg2
import requests
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI(
    title="Arabic RAG API",
    description="A Retrieval-Augmented Generation API for Arabic legal questions.",
    version="1.0.0",
)


# ── Config ──────────────────────────────────────────────
DB_CONFIG = {
    "dbname": "arabic_rag_qwa",
    "user": "macbook",
    "password": "",
    "host": "localhost",
    "port": 5432,
}
EMBED_MODEL = "intfloat/multilingual-e5-large"
LLAMA_SERVER = "http://localhost:8080/v1/chat/completions"
TOP_K = 3  # number of chunks to retrieve
TABLE_NAME = "goldeniqama_documents"  # name of the table containing the documents
# ──────────────────────────────────────────

# Load model once at startup — not on every request
model = SentenceTransformer(EMBED_MODEL)


# ── Request/Response schemas ──
class QueryRequest(BaseModel):
    question: str


class ChunkResult(BaseModel):
    content: str
    similarity: float
    chunk_index: int


class QueryResponse(BaseModel):
    question: str
    answer: str
    chunks: list[ChunkResult]


@app.get("/health", summary="Health check endpoint")
def health_check():
    """Health check endpoint to verify that the API is running."""
    return {"status": "ok", "message": "API is running."}


@app.post("/query", response_model=QueryResponse)
def query(body: QueryRequest):
    # Step 1 — embed question
    embedding = model.encode(f"query: {body.question}").tolist()

    # Step 2 — retrieve from pgvector
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT content, chunk_index,
               1 - (embedding <=> %s::vector) AS similarity
        FROM {TABLE_NAME}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """,
        (embedding, embedding, TOP_K * 3),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()

    # Step 3 — filter noise
    chunks = []
    for row in rows:
        content, chunk_index, similarity = row
        if len(content) < 80:
            continue
        if "______" in content:
            continue
        chunks.append(
            ChunkResult(
                content=content,
                similarity=round(float(similarity), 4),
                chunk_index=chunk_index,
            )
        )
        if len(chunks) == TOP_K:
            break

    # Step 4 — build prompt
    context = "\n\n".join(
        [f"[مقطع {i + 1}]:\n{c.content}" for i, c in enumerate(chunks)]
    )
    prompt = f"""أنت مساعد قانوني متخصص في نظام الإقامة المميزة في المملكة العربية السعودية.
أجب على السؤال بناءً على النصوص التالية فقط. إذا لم تجد الإجابة في النصوص، قل: "لا تتوفر هذه المعلومات في الوثائق المتاحة".

النصوص:
{context}

السؤال: {body.question}

الإجابة:"""

    # Step 5 — call ALLaM
    response = requests.post(
        LLAMA_SERVER,
        json={
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 500,  # was 300
            "temperature": 0,
        },
    )
    answer = response.json()["choices"][0]["message"]["content"]

    return QueryResponse(question=body.question, answer=answer, chunks=chunks)
