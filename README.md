# Arabic RAG System — Project Documentation

> **Project:** Arabic RAG (Retrieval-Augmented Generation) over PDPL documents  
> **Stack:** Python · llama.cpp · ALLaM-7B · multilingual-e5-large · PostgreSQL + pgvector · NestJS (upcoming)  
> **Goal:** Build an Arabic-language AI system that answers questions grounded in real Saudi regulatory documents

---

## Architecture Overview

```
User Question (Arabic)
      ↓
Embedding model (multilingual-e5-large)
      ↓
Question vector
      ↓
pgvector cosine search → Top 3–5 matching chunks
      ↓
ALLaM-7B (via llama-server) — generates answer grounded in retrieved chunks
      ↓
Arabic answer
```

---

## Environment Setup

### Python virtual environment

```bash
cd ~/Projects/arabic-rag
python3 -m venv .venv
source .venv/bin/activate
```

### Installed packages

```bash
pip install pymupdf sentence-transformers psycopg2-binary langchain-text-splitters unicodedata2
```

---

## Component 1 — ALLaM-7B (Generation Model)

### What it does
Generates Arabic answers given a question + retrieved context chunks.

### Key specs
| Parameter | Value |
|---|---|
| Model size | 7B parameters |
| Context window | 4096 tokens |
| Pretraining | 4T English + 1.2T Arabic tokens |
| Instruction pairs | 7M |
| Owner | HUMAIN (PIF) — originally by SDAIA |

### Why GGUF instead of full model
The full float16 model requires ~14GB RAM. On a 16GB M3 Mac with macOS overhead, this causes heavy swap (10GB+) and inference hangs. The Q4_K_M quantized GGUF is ~4–5GB and runs at 29–33 tokens/sec with no swap.

### Installation

```bash
brew install llama.cpp
```

### Running ALLaM locally (interactive)

```bash
llama-cli --hf-repo Omartificial-Intelligence-Space/ALLaM-7B-Instruct-preview-Q4_K_M-GGUF \
  --hf-file allam-7b-instruct-preview-q4_k_m.gguf \
  -p "من أنت؟" \
  -n 200
```

### Running ALLaM as a persistent API server

```bash
llama-server --hf-repo Omartificial-Intelligence-Space/ALLaM-7B-Instruct-preview-Q4_K_M-GGUF \
  --hf-file allam-7b-instruct-preview-q4_k_m.gguf \
  --port 8080
```

Exposes OpenAI-compatible API at `http://localhost:8080/v1/chat/completions`

### Test the server

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "من أنت؟"}]}'
```

### Validated behaviors
- ✅ Answers in clean MSA Arabic
- ✅ Follows context correctly (72-hour PDPL test)
- ✅ Does NOT hallucinate when given correct context
- ✅ 29–33 tokens/sec on M3 16GB via GGUF

---

## Component 2 — Embedding Model (multilingual-e5-large)

### What it does
Converts Arabic text into 1024-dimensional vectors that capture semantic meaning. Used for both document ingestion and query-time retrieval. **Does not generate text — only produces vectors.**

### Critical usage rule
The e5 model requires specific prefixes:
- **Documents:** `"passage: " + text`
- **Questions:** `"query: " + text`

Without these prefixes, similarity scores are compressed and retrieval quality drops significantly.

### Installation

```bash
pip install sentence-transformers
```

### Usage

```python
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("intfloat/multilingual-e5-large")

# For documents (ingestion)
doc_embedding = embedder.encode("passage: يلتزم المتحكم بإبلاغ الهيئة خلال 72 ساعة")

# For questions (query time)
query_embedding = embedder.encode("query: ما هو الوقت المحدد للإبلاغ عن حوادث البيانات؟")
```

### Validated retrieval ranking test

```
Query: ما هو الوقت المحدد للإبلاغ عن حوادث البيانات؟

0.8505 — يلتزم المتحكم بإبلاغ الهيئة خلال 72 ساعة  ✅ #1 (correct answer)
0.7863 — يحق لصاحب البيانات طلب حذف بياناته         (related PDPL topic)
0.7826 — يجب الحصول على موافقة الشخص قبل جمع بياناته (related PDPL topic)
0.7020 — الطماطم من الخضروات الغنية بفيتامين سي      (unrelated)
0.6981 — كرة القدم هي رياضة جماعية                   (unrelated)
```

Correct answer ranked #1. Retrieval confirmed working.

---

## Component 3 — PostgreSQL + pgvector (Vector Database)

### Database details
| Setting | Value |
|---|---|
| Database name | `arabic_rag` |
| User | `macbook` |
| Host | `localhost` |
| Port | `5432` |
| Extension | `vector` (pgvector) |

### Setup SQL

```sql
-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create documents table
CREATE TABLE pdpl_documents (
  id          SERIAL PRIMARY KEY,
  content     TEXT NOT NULL,
  embedding   VECTOR(1024),
  source_file TEXT,
  chunk_index INT,
  created_at  TIMESTAMP DEFAULT NOW()
);

-- Create HNSW index for fast cosine similarity search
CREATE INDEX ON pdpl_documents
USING hnsw (embedding vector_cosine_ops);
```

### Why HNSW index
Without index: scans every row one by one (O(n) — unusable at scale)  
With HNSW: navigates a "hub map" to nearest vectors directly (milliseconds regardless of table size)

### pgvector installation (if not present)

```bash
brew install pgvector
brew services restart postgresql@16
```

---

## Component 4 — Ingestion Pipeline

### File location
`~/Projects/arabic-rag/scripts/ingest.py`

### Pipeline steps
1. Extract text from Arabic PDF using `pymupdf`
2. Clean text — remove noise lines, normalize Arabic encoding
3. Split into 500-character chunks with 50-character overlap
4. Embed each chunk with `multilingual-e5-large` (with `passage:` prefix)
5. Store chunk text + embedding vector in `pdpl_documents`

### Key issues encountered and fixes

**Issue 1: Arabic Presentation Form encoding**  
PDF stores Arabic in legacy ligature form (Unicode FE70-FEFF range), which makes letters garbled and mismatched with standard Arabic.  
**Fix:** `unicodedata.normalize('NFKC', text)` converts all presentation forms to standard Unicode (0600-06FF)

**Issue 2: Noise chunks (single chars, page numbers, symbols)**  
PDF extraction includes headers, page decorations, and section numbers as separate text elements.  
**Fix:** Filter lines shorter than 20 characters AND lines containing no Arabic characters

### Complete `ingest.py`

```python
import fitz
import psycopg2
import re
import unicodedata
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_PATH     = "../documents/PersonalDataProtectionLaw.pdf"
DB_CONFIG    = {
    "dbname":   "arabic_rag",
    "user":     "macbook",
    "password": "",
    "host":     "localhost",
    "port":     5432
}
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 50
EMBED_MODEL   = "intfloat/multilingual-e5-large"


def extract_text(pdf_path: str) -> str:
    print(f"📄 Extracting text from {pdf_path}...")
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    print(f"✅ Extracted {len(text)} characters from {len(doc)} pages")
    return text


def clean_text(text: str) -> str:
    # Normalize Arabic Presentation Forms → standard Unicode
    text = unicodedata.normalize('NFKC', text)
    # Remove noise lines
    lines = text.split('\n')
    clean_lines = [
        line.strip() for line in lines
        if len(line.strip()) >= 20
        and re.search(r'[\u0600-\u06FF]', line)
    ]
    return '\n'.join(clean_lines)


def chunk_text(text: str) -> list[str]:
    print("✂️  Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", "،", " "]
    )
    chunks = splitter.split_text(text)
    print(f"✅ Created {len(chunks)} chunks")
    return chunks


def embed_chunks(chunks: list[str], model) -> list[list[float]]:
    print("🔢 Embedding chunks...")
    prefixed = [f"passage: {chunk}" for chunk in chunks]
    embeddings = model.encode(prefixed, show_progress_bar=True)
    print(f"✅ Generated {len(embeddings)} embeddings of size {embeddings.shape[1]}")
    return embeddings.tolist()


def store_in_db(chunks: list[str], embeddings: list, source_file: str):
    print("💾 Storing in database...")
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    cur.execute("DELETE FROM pdpl_documents WHERE source_file = %s", (source_file,))
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        cur.execute(
            "INSERT INTO pdpl_documents (content, embedding, source_file, chunk_index) VALUES (%s, %s, %s, %s)",
            (chunk, embedding, source_file, i)
        )
    conn.commit()
    cur.close()
    conn.close()
    print(f"✅ Stored {len(chunks)} chunks in arabic_rag database")


def main():
    print("\n🚀 Starting Arabic RAG ingestion pipeline\n")
    text = extract_text(PDF_PATH)
    text = clean_text(text)
    print(f"📊 After cleaning: {len(text)} characters remain")
    chunks = chunk_text(text)
    print(f"\n📝 First chunk preview:\n{chunks[0][:200]}\n")
    print("⏳ Loading embedding model...")
    model = SentenceTransformer(EMBED_MODEL)
    print("✅ Model loaded")
    embeddings = embed_chunks(chunks, model)
    store_in_db(chunks, embeddings, "PersonalDataProtectionLaw.pdf")
    print(f"\n🎉 Ingestion complete! → {len(chunks)} Arabic chunks searchable in pgvector\n")


if __name__ == "__main__":
    main()
```

### Current ingestion results
| Metric | Value |
|---|---|
| Source document | PersonalDataProtectionLaw.pdf (PDPL) |
| Pages | 22 |
| Raw characters extracted | 40,974 |
| After cleaning | 36,150 |
| Chunks stored | 81 |
| Embedding dimensions | 1024 |
| Index type | HNSW cosine |

---

## Component 5 — Query Pipeline

### File location
`~/Projects/arabic-rag/scripts/query.py`

### What it does
Runs the full RAG query flow end to end: embeds a user's Arabic question, retrieves the most relevant chunks from `pdpl_documents`, builds a grounded prompt, and sends it to ALLaM (via llama-server) to generate an answer.

### Pipeline steps
1. `embed_query` — embeds the question with the required `query:` prefix using `multilingual-e5-large`
2. `retrieve_chunks` — runs a cosine similarity search (`<=>` operator) against pgvector, returning the top `TOP_K` chunks with `content`, `source_file`, `chunk_index`, and `similarity`
3. `build_prompt` — assembles an Arabic system prompt instructing the model to answer only from the retrieved chunks, and to reply with "لا تتوفر هذه المعلومات في الوثائق المتاحة" if the answer isn't present
4. `ask_allam` — POSTs the prompt to the local llama-server OpenAI-compatible endpoint and extracts the generated answer
5. `query` — orchestrates steps 1–4 for a single question and returns `{"question", "chunks", "answer"}`

### Config
| Setting | Value |
|---|---|
| Embedding model | `intfloat/multilingual-e5-large` |
| LLM endpoint | `http://localhost:8080/v1/chat/completions` |
| Top-K chunks retrieved | 3 |

### Running it

```bash
python scripts/query.py
```

`main()` loads the embedding model once and runs `query()` over a fixed list of test PDPL questions, printing retrieved chunks and generated answers for each.

---

## Current State

### What's working
- ✅ ALLaM-7B running locally via llama-server (29–33 t/s)
- ✅ Embedding model validated with ranked retrieval test
- ✅ pgvector database set up with HNSW index
- ✅ 81 Arabic PDPL chunks ingested, cleaned, and embedded
- ✅ End-to-end ingestion pipeline complete
- ✅ Query script — embed question → pgvector search → ALLaM generation

### What's next
- ⏳ FastAPI wrapper around ALLaM + embedding
- ⏳ NestJS service calling the Python API
- ⏳ Eval harness — measure retrieval accuracy and hallucination rate
- ⏳ Jais model comparison vs ALLaM

---

## Project Structure

```
arabic-rag/
├── documents/
│   └── PersonalDataProtectionLaw.pdf
├── scripts/
│   ├── ingest.py
│   └── query.py
└── .venv/
```

---

## Known Issues & Notes

| Issue | Status | Notes |
|---|---|---|
| Arabic word order reversed in some chunks | Known, not blocking | PDF RTL extraction artifact. Embedding model still understands semantics. Fix later. |
| HuggingFace unauthenticated warning | Minor | Set `HF_TOKEN` env var to suppress and get higher rate limits |
| ALLaM full model too large for 16GB | Fixed | Switched to Q4_K_M GGUF (~4-5GB). Full model causes 10GB+ swap on M3 16GB. |
| Arabic Presentation Form encoding | Fixed | `unicodedata.normalize('NFKC', text)` resolves it |

---

*Last updated: July 2026*