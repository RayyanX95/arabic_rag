import psycopg2  # For connecting to PostgreSQL pgvector database
import requests
from sentence_transformers import (
    SentenceTransformer,  # For loading the embedding model and encoding text into vectors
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
# ────────────────────────────────────────────────────────


def embed_query(question: str, model) -> list[float]:
    """Embed the user question with query: prefix.

    Args:
        question: raw question text, e.g. "ما هي حقوق صاحب البيانات؟"
        model: a loaded SentenceTransformer instance.

    Returns:
        A flat list of floats (the embedding vector), e.g. [0.012, -0.034, ...],
        with length equal to the model's embedding dimension.
    """
    embedding = model.encode(f"query: {question}")
    return embedding.tolist()


def retrieve_chunks(query_embedding: list[float], top_k: int) -> list[dict]:
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    # Fetch more rows than needed so we can filter noise in Python
    cur.execute(
        """
        SELECT content, source_file, chunk_index,
               1 - (embedding <=> %s::vector) AS similarity
        FROM qwa_documents
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """,
        (query_embedding, query_embedding, top_k * 3),  # fetch 3x more
    )

    rows = cur.fetchall()
    cur.close()
    conn.close()

    # Filter noise in Python
    clean = []
    for row in rows:
        content = row[0]
        # Skip if too short
        if len(content) < 80:
            continue
        # Skip table of contents lines (many consecutive underscores)
        if "______" in content and len(content) < 200:
            continue
        clean.append(
            {
                "content": content,
                "source_file": row[1],
                "chunk_index": row[2],
                "similarity": round(float(row[3]), 4),
            }
        )
        if len(clean) == top_k:
            break

    return clean


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Build the RAG prompt — context + question.

    Args:
        question: raw question text.
        chunks: list of dicts as returned by retrieve_chunks (each must
            contain a "content" key).

    Returns:
        A single Arabic-language prompt string containing system
        instructions, the numbered chunk contents, and the question,
        ready to send directly to the LLM as the user message.
    """
    context = "\n\n".join(
        [f"[مقطع {i + 1}]:\n{chunk['content']}" for i, chunk in enumerate(chunks)]
    )

    return f"""أنت مساعد متخصص في خدمات منصة قوى لسوق العمل السعودي.
    تساعد أصحاب العمل والموظفين على فهم خدمات المنصة وشروطها وطرق استخدامها.
    أجب على السؤال بناءً على النصوص التالية فقط. إذا لم تجد الإجابة في النصوص، قل: "لا تتوفر هذه المعلومات في الوثائق المتاحة".

    النصوص:
    {context}

    السؤال: {question}

    الإجابة:"""


def ask_allam(prompt: str) -> str:
    """Send the prompt to ALLaM via llama-server.

    Args:
        prompt: full text prompt (as built by build_prompt) to send as
            the single user message.

    Returns:
        The generated answer text, extracted from the OpenAI-compatible
        response JSON at response["choices"][0]["message"]["content"].
    """
    response = requests.post(
        LLAMA_SERVER,
        json={
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 300,
            "temperature": 0,
        },
    )
    return response.json()["choices"][0]["message"]["content"]


def query(question: str, model) -> dict:
    """Full RAG pipeline: question → retrieve → generate.

    Args:
        question: raw question text.
        model: a loaded SentenceTransformer instance, used to embed the question.

    Returns:
        A dict shaped:
            {
                "question": str,        # the original question
                "chunks": list[dict],   # retrieved chunks, see retrieve_chunks
                "answer": str,          # generated answer text
            }
    """

    print(f"\n❓ Question: {question}")
    print("─" * 60)

    # Step 1 — Embed question
    print("🔢 Embedding question...")
    query_embedding = embed_query(question, model)

    # Step 2 — Retrieve chunks
    print(f"🔍 Searching pgvector for top {TOP_K} chunks...")
    chunks = retrieve_chunks(query_embedding, TOP_K)

    print(f"\n📄 Retrieved chunks:")
    for i, chunk in enumerate(chunks):
        print(
            f"  [{i + 1}] similarity={chunk['similarity']} | {chunk['content'][:80]}..."
        )

    # Step 3 — Build prompt
    prompt = build_prompt(question, chunks)

    # Step 4 — Generate answer
    print(f"\n⏳ Generating answer with ALLaM...")
    answer = ask_allam(prompt)

    print(f"\n✅ Answer:\n{answer}")
    print("─" * 60)

    return {"question": question, "chunks": chunks, "answer": answer}


def main():
    """Entry point: loads the embedding model and runs query() over a fixed
    list of test questions. Takes no args and returns nothing (None)."""
    print("\n🚀 Arabic RAG Query System — QWA\n")
    print("⏳ Loading embedding model...")
    model = SentenceTransformer(EMBED_MODEL)
    print("✅ Model ready\n")

    # Test questions
    questions = [
        "ما هي خدمات منصة قوى المتاحة لأصحاب العمل؟",
        "ما هي شروط الحصول على شهادة السعودة؟",
        "ما هي أنواع طلبات نقل العامل المتاحة في قوى؟",
        "ما هي شروط خدمة تغيير مهنة العامل؟",
        "ما هي معايير مؤشر جودة التوطين في منصة قوى؟",
        "ما الفرق بين لائحة العمل النموذجية والمخصصة؟",
    ]

    results = []
    for question in questions:
        result = query(question, model)
        results.append(result)

    print("✅✅✅✅✅✅✅✅✅✅✅ HERE ARE THE RESULTS: ✅✅✅✅✅✅✅✅✅✅✅✅\n")
    for i, result in enumerate(results):
        print(f"  [{i + 1}] {result['question']} → {result['answer']}")


if __name__ == "__main__":
    main()
