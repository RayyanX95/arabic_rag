import psycopg2  # For connecting to PostgreSQL pgvector database
import requests
from sentence_transformers import (
    SentenceTransformer,  # For loading the embedding model and encoding text into vectors
)
from torch import var  # For sending HTTP requests to llama-server

# ── Config ──────────────────────────────────────────────
DB_CONFIG = {
    "dbname": "arabic_rag",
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
    """Find the most similar chunks in pgvector.

    Args:
        query_embedding: flat list of floats, same dimension as the
            embeddings stored in pgvector (output of embed_query).
        top_k: number of nearest chunks to return.

    Returns:
        A list of up to top_k dicts, ordered by descending similarity, each shaped:
            {
                "content": str,        # chunk text
                "source_file": str,    # originating PDF filename
                "chunk_index": int,    # position of chunk within its source file
                "similarity": float,   # cosine similarity, rounded to 4 decimals
            }
    """
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    # <=> is pgvector's cosine distance operator (0 = identical, 2 = opposite).
    # 1 - distance converts it into cosine similarity (1 = identical, 0 = unrelated).
    # ORDER BY sorts closest matches first; LIMIT keeps only the top_k nearest.
    # query_embedding/top_k are passed as parameters (not string-interpolated)
    # to avoid SQL injection.
    # %s is psycopg2's placeholder: it gets safely substituted with each value
    # from the tuple below (in order) when the query executes.
    # ::vector is Postgres's cast syntax: it tells Postgres to interpret the
    # substituted value (query_embedding, a Python list of floats) as the
    # pgvector `vector` type, so it can be compared to the `embedding` column
    # (also `vector`) using <=>. Without the cast, Postgres wouldn't know how
    # to parse the incoming array literal as a vector.
    cur.execute(
        """
        SELECT content, source_file, chunk_index,
               1 - (embedding <=> %s::vector) AS similarity
        FROM pdpl_documents
        ORDER BY embedding <=> %s::vector
        LIMIT %s
        """,
        (query_embedding, query_embedding, top_k),
    )

    rows = cur.fetchall()
    cur.close()
    conn.close()

    # rows sample output:
    # [
    #     (
    #         "فاظ الخاصة بكل من فئات البيانات الشخصية، ما أمكن ذلك.\n.فئات الجهات التي يتم الإفصاح لها عن البيانات الشخصية\nوصف لعمليات نقل البيانات الشخصية إلى خارج المملكة، بما في ذلك المسوغات النظامية\nلعمليات النقل والجهات التي يتم نقل البيانات الشخصية إليها.\nراءات والوسائل التنظيمية والإدارية والتقنية التي تضمن المحافظة على البيانات\nالشخصية، ما أمكن ذلك.\n.تضع الجهة المختصة نماذج استرشادية لسجلات أنشطة معالجة البيانات الشخصية\nالتحكم لجهات الوطني السجل :والثلاثون الرابعة المادة",
    #         "PersonalDataProtectionLaw.pdf",
    #         74,
    #         0.8537841505378149,
    #     ),
    #     (
    #         "الفرعية )أ( إلى )ز( متوفرة مسبقاً لصاحب البيانات الشخصية، أو إذا كان تقديم تلك المعلومات يتعارض\nمع أي من الأنظمة السارية في المملكة.\nت الشخصية من غير صاحبها مباشرة\nعلى جهة التحكم عند تلقيها للبيانات\nالشخصية القيام -دون تأخر غير مبرر-\n) وخلال مدة لا تتجاوز30\n( يوماً اتخاذ الخطوات اللازمة لإبلاغ\nصاحب البيانات الشخصية بما نصت عليه الفقرة )1( من هذه المادة إضافة إلى فئات البيانات ا\nالتي تتم معالجتها، والمصدر الذي تم من خلاله حصول جهة التحكم على البيانات الشخصية.\n) لا يطبق مع ما ورد في الفقرة3",
    #         "PersonalDataProtectionLaw.pdf",
    #         9,
    #         0.8520682013238454,
    #     ),
    #     (
    #         "له عن البيانات الشخصية.\nعلى جهة التحكم إصدار التعليمات لجهة المعالجة بشكل واضح، وفي حال مخالفة تعليمات جهة\nالتحكم لأي من الأنظمة المعمول بها في المملكة، فيكون على جهة المعا\nلجة إشعار جهة التحكم\nبذلك كتابةً ودون تأخير.\nتكون جهة التحكم مسؤولة عن التحقق من التزام جهة المعالجة\nالمعالجة وفقاً لأحكام النظام ولوائحه، وضمان استيفائها لكافة المتطلبات النظامية في هذا الشأن،\nسواء تمت المعالجة من قبلها أو من قبل\nجهة أخرى نيابةً عنها، ويكون لجهة التحكم تعيين طرف آخر",
    #         "PersonalDataProtectionLaw.pdf",
    #         34,
    #         0.8488068726083634,
    #     ),
    # ]

    return [
        {
            "content": row[0],
            "source_file": row[1],
            "chunk_index": row[2],
            "similarity": round(float(row[3]), 4),
        }
        for row in rows
    ]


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

    return f"""أنت مساعد قانوني متخصص في نظام حماية البيانات الشخصية في المملكة العربية السعودية.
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
    print(f"✅  Response: {response.status_code} {response.json()}")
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
    print("\n🚀 Arabic RAG Query System — PDPL\n")
    print("⏳ Loading embedding model...")
    model = SentenceTransformer(EMBED_MODEL)
    print("✅ Model ready\n")

    # Test questions
    questions = [
        "ما هو الوقت المحدد للإبلاغ عن حوادث البيانات الشخصية؟",
        "ما هي حقوق صاحب البيانات الشخصية؟",
        "ما هي شروط نقل البيانات الشخصية خارج المملكة؟",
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
