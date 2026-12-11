# Company Policy Q&A Assistant

A retrieval-augmented generation (RAG) API for Kestrel Nova Ltd's company policies built with FastAPI, ChromaDB, and Groq. It indexes Markdown policy sections in memory on startup and enforces a strict JSON contract backed by programmatic verbatim citation verification and grounded out-of-scope refusals.

## Quickstart (Setup & Run)

### Prerequisites
- **Python 3.12+** (pinned to `3.12` in `.python-version`, `requires-python = ">=3.12"` in `pyproject.toml`)
- **[`uv`](https://docs.astral.sh/uv/)** for dependency and environment management
- **A Groq API key** (`GROQ_API_KEY`)

### 4-Step Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/01faruq/company-policy-rag-assistant.git
   cd company-policy-rag-assistant
   ```

2. Create `.env` from the template and set `GROQ_API_KEY`:
   ```bash
   cp .env.example .env
   ```

3. Install dependencies:
   ```bash
   uv sync
   ```

4. Start the API server (defaults to `0.0.0.0:8000`, configurable via `PORT`):
   ```bash
   uv run python -m policy_qa.main
   ```

> **Startup note:** On startup, FastAPI's `lifespan` hook runs `ingest_policies` and builds an in-memory ChromaDB index. On the very first run, ChromaDB auto-downloads the ONNX `all-MiniLM-L6-v2` embedding model (~80 MB, cached locally thereafter); indexing all 48 policy sections takes ~1–2 seconds.

### Example Requests (`curl`)

**Health check:**
```bash
curl -s http://localhost:8000/health
```

**Single-policy lookup (Q9):**
```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How much paternity leave do I get?"}'
```

**Multi-document retrieval across `04_business_travel_policy` and `05_expense_reimbursement_policy` (Q11):**
```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim?"}'
```

**Out-of-scope refusal (Q14):**
```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Can I bring my dog to the office?"}'
```

**API contract summary:**
- `GET /health` -> `200` `{"status": "ok"}`
- `POST /ask` -> `200` `{"question": "...", "answered": bool, "answer": "...", "citations": [{"doc_id": "...", "section": "...", "quote": "..."}]}` with `question` echoed verbatim as received
- Invalid input (missing/blank `question` or >1000 chars) -> `422` `{"error": "..."}`
- Provider or internal failure -> `500` `{"error": "..."}` (never masked as `200` with `answered: false`)

### Tests & Evaluation

Run the API contract test suite (`pytest`):
```bash
uv run pytest
```

Run the 15-question end-to-end evaluation against a running server (`API_URL` defaults to `http://localhost:8000/ask`):
```bash
uv run python scripts/evaluate.py
```

## Models & Stack

| Component | Choice | Details & Configuration |
| :--- | :--- | :--- |
| **LLM** | `openai/gpt-oss-120b` (Groq SDK) | `temperature=0.0`, JSON mode (`{"type": "json_object"}`), `30.0s` timeout |
| **Embedding Model** | ONNX `all-MiniLM-L6-v2` | ChromaDB default local ONNX runtime, 384-dim, CPU, zero external API keys |
| **Vector Store** | ChromaDB (in-memory) | `chromadb.Client()`, `hnsw:space="cosine"`, built at FastAPI `lifespan` startup |
| **API Framework** | FastAPI + Uvicorn + Pydantic v2 | `pydantic-settings` config, sync `def /ask` route (non-blocking threadpool execution) |

## Architecture & Project Layout

At startup, `ingest_policies` parses all Markdown policy files into section-level `PolicyChunk` records and upserts them into an in-memory ChromaDB collection. On each `POST /ask` request, `PolicyQAService` retrieves the top `7` sections via cosine similarity and passes their `raw_text` to `PolicyGenerator`, which prompts Groq in strict JSON mode and programmatically verifies every returned `(doc_id, section, quote)` against the retrieved chunks before responding.

```text
company-policy-rag-assistant/
├── .env.example
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
├── README.md
├── WRITEUP.md
├── results.csv
├── data/
│   ├── test_questions.csv
│   └── policies/
│       ├── 01_annual_leave_policy.md
│       ├── 02_sick_leave_policy.md
│       ├── 03_remote_and_hybrid_work_policy.md
│       ├── 04_business_travel_policy.md
│       ├── 05_expense_reimbursement_policy.md
│       ├── 06_it_equipment_and_security_policy.md
│       ├── 07_learning_and_development_policy.md
│       ├── 08_parental_leave_policy.md
│       ├── 09_code_of_conduct_gifts_policy.md
│       └── 10_working_hours_and_overtime_policy.md
├── scripts/
│   └── evaluate.py
├── src/
│   └── policy_qa/
│       ├── __init__.py
│       ├── config.py
│       ├── generator.py
│       ├── ingest.py
│       ├── main.py
│       ├── retriever.py
│       ├── schemas.py
│       └── service.py
└── tests/
    └── test_api.py
```

## Design Choices & Trade-Offs

### 1. Section-Aware Chunking
Policies are structured with numbered Markdown headings, so `ingest.py` splits each file using `^##\s+(\d+)\.\s+(.+)$` instead of fixed token windows. Across the 10 policy files (~2,026 words / ~2,700–3,000 tokens total), this produces **48 atomic chunks** averaging ~63 tokens per chunk. Each chunk stores two representations:
- `embedding_text`: prepends `{doc_title} > {section}. {section_title}\n{raw_text}` so short subsections (e.g., `Approvals`, `Equipment`) retain document context during dense retrieval.
- `raw_text`: untouched section body stored in ChromaDB metadata and passed to the generator/verifier so verbatim quote matching never fails on synthetic header text.

### 2. Local Embeddings & In-Memory Vector Store
Using ChromaDB's built-in ONNX `all-MiniLM-L6-v2` and `chromadb.Client()` eliminates extra API keys, Ollama sidecars, and external database processes. Indexing 48 chunks at FastAPI startup takes ~1–2 seconds with zero stale-index risk across code edits. The trade-off is cold-start latency and lack of persistence; at larger document counts or frequent policy updates, ingestion should move to an offline pipeline backed by a persistent vector store (e.g., Chroma `HttpClient`, Qdrant, or `pgvector`).

### 3. Retrieval Depth (`top_k = 7`)
Before wiring the LLM, I benchmarked standalone retrieval across all 15 questions:
- **`top_k = 1`** missed Q4 (`03_remote_and_hybrid_work_policy#1` ranked #2 at `0.434`), Q6 (`05_expense_reimbursement_policy#2` ranked #2 at `0.5848`), and Q7 (`06_it_equipment_and_security_policy#2` ranked #2 at `0.3734`).
- **`top_k = 5`** failed multi-document recall on **Q11** (domestic hotel limit + approval rule): `04_business_travel_policy#4` ranked #1 (`0.7146`), while `NGN`-heavy distractor chunks (`Per diem`, `Home working allowance`, `Limits and exclusions`, `Claims`) crowded `05_expense_reimbursement_policy#3` down to rank #6 (`0.498`).
- **`top_k = 7`** captures both required policy sections for Q11 while keeping retrieved context at **~440 tokens** — an **85.4% reduction** compared to the full ~3,014-token corpus — without hurting refusal accuracy.

### 4. Refusal & Citation Verification (Defense in Depth)
Empirical retrieval scores proved that static cosine-similarity thresholds fail on this corpus:
- **Q7 (answerable — lost laptop):** true source chunk `06_it_equipment_and_security_policy#2` scored **`0.3734`**.
- **Q15 (unanswerable — stock option vesting):** top irrelevant chunk (`01_annual_leave_policy#5`) scored **`0.3952`**.

Any threshold strict enough to block Q15 would trigger false refusals on Q7. Instead, safety relies on two layers:
1. **Strict grounded generation:** `SYSTEM_PROMPT` with `temperature=0.0`, enforced JSON output, and prompt-injection resistance.
2. **Programmatic verbatim quote check:** `PolicyGenerator` verifies every `(doc_id, section)` exists in the retrieved set and checks `_normalize(quote) in _normalize(raw_text)` (stripping Markdown `*#\-` tokens and collapsing whitespace/case). Unverified citations are dropped; if zero valid citations remain, the service flips the response to a safe refusal (`answered: false`, `"The policy documents do not contain information about this."`).

### 5. RAG vs. Prompt Caching Trade-Off
A static ~3,014-token corpus could fit inside a single cached prompt in production, avoiding retrieval misses altogether. I chose full RAG here because retrieving `top_k = 7` cuts per-query prompt context to ~440 tokens (85.4% smaller), isolates exact `(doc_id, section)` provenance for citation verification, and scales cleanly as the policy library grows from 10 documents to hundreds.

## Evaluation Summary

Full 15-question evaluation results are recorded in [results.csv](results.csv), with failure analysis and next improvements detailed in [WRITEUP.md](WRITEUP.md).

- **11 correct answers** (`correct`: Q1–Q6, Q8–Q12)
- **3 correct refusals** (`correct_refusal`: Q13–Q15)
- **1 failure** (`partially_correct`: Q7 — correctly states reporting the lost laptop to IT Support within 24 hours for remote lock and wipe, but over-applies the theft-only police report sentence)
- **0 wrong refusals · 0 missed refusals**

| ID | Topic | Answered | Citations | Outcome |
| :---: | :--- | :---: | :--- | :--- |
| 1 | Annual leave after probation | `true` | `01_annual_leave_policy#3` | `correct` |
| 2 | Unused leave carryover and deadline | `true` | `01_annual_leave_policy#5` | `correct` |
| 3 | Medical certificate threshold | `true` | `02_sick_leave_policy#3` | `correct` |
| 4 | Expected in-office anchor days | `true` | `03_remote_and_hybrid_work_policy#1` | `correct` |
| 5 | International travel lead time | `true` | `04_business_travel_policy#2` | `correct` |
| 6 | Expense claim deadline | `true` | `05_expense_reimbursement_policy#2` | `correct` |
| 7 | Lost work laptop procedure | `true` | `06_it_equipment_and_security_policy#2` | `partially_correct` |
| 8 | Yearly training and courses budget | `true` | `07_learning_and_development_policy#1` | `correct` |
| 9 | Paternity leave entitlement | `true` | `08_parental_leave_policy#2` | `correct` |
| 10 | Supplier gift worth NGN 25,000 | `true` | `09_code_of_conduct_gifts_policy#2` | `correct` |
| 11 | Domestic hotel limit & approval | `true` | `04_business_travel_policy#4`, `05_expense_reimbursement_policy#3` | `correct` |
| 12 | Certification clawback & unused leave payout | `true` | `07_learning_and_development_policy#4`, `01_annual_leave_policy#6` | `correct` |
| 13 | Company pension contribution | `false` | — | `correct_refusal` |
| 14 | Bringing a dog to the office | `false` | — | `correct_refusal` |
| 15 | Stock options vesting schedule | `false` | — | `correct_refusal` |
