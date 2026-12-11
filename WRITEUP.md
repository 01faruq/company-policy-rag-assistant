# Engineering Write-Up: Company Policy Q&A Assistant

## 1. Development Approach: Isolate, Measure, Then Iterate
Rather than building the full RAG pipeline end-to-end and debugging everything at once, I separated the project into independently testable layers:
1. **Contract-first API layer** (FastAPI + Pydantic + custom `422`/`500` handlers verified by `pytest`).
2. **Standalone retrieval benchmark** across all 15 questions *before* wiring an LLM.
3. **Grounded generation + programmatic quote verification**, followed by a full manual audit of every row in `results.csv`.

Testing retrieval in isolation immediately surfaced two failure modes that shaped the final system.

---

## 2. Where the System Failed & What Changed

### Failure 1 (Caught & Fixed During Development): Multi-Document Recall Miss on Q11
- **Question 11:** *"I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim?"*
- **What went wrong at `top_k = 5`:** Pure dense retrieval (`all-MiniLM-L6-v2`) placed `04_business_travel_policy#4` (Accommodation) at rank #1 (`0.7146`), answering the hotel limit, but pushed `05_expense_reimbursement_policy#3` (Approvals) out of the top 5. Distractor chunks containing `NGN` figures (`Per diem`, `Home working allowance`, `Limits and exclusions`) crowded the short `Approvals` section out of the retrieved set.
- **Fix & verification:** Increasing retrieval depth to `top_k = 7` brought `05_expense_reimbursement_policy#3` into context while keeping total retrieved context compact (~440 tokens). End-to-end evaluation then answered both halves of Q11 accurately and cited both `04_business_travel_policy#4` and `05_expense_reimbursement_policy#3`.

### Failure 2 (Empirical Guardrail Finding): Why Similarity Thresholds Fail Refusals
Before writing the prompt, I tested whether a cosine-similarity cutoff could trigger refusals cheaply before calling the LLM. Comparing retrieval scores disproved that hypothesis:
- **Q7 (answerable — lost laptop):** Target section `06_it_equipment_and_security_policy#2` scored **`0.3734`**.
- **Q15 (unanswerable — stock option vesting):** Top irrelevant chunk (`01_annual_leave_policy#5`) scored **`0.3952`**.

Because an out-of-scope query scored higher than an answerable query's true source chunk, relying on a static similarity cutoff would have caused false refusals. Moving refusal enforcement to strict grounded prompting (`temperature=0.0`) backed by programmatic quote verification achieved **3/3 correct refusals** and **0 wrong refusals**.

### Failure 3 (Remaining Failure in `results.csv`): Precision Over-Inclusion on Q7
- **Question 7:** *"I lost my work laptop. What should I do?"*
- **Source policy (`06_it_equipment_and_security_policy#2`):**
  > *"Report a lost or stolen device to IT Support (it-support@kestrelnova.example) within 24 hours. IT will remotely lock and wipe the device. Theft must also be reported to the police, and the report reference shared with IT."*
- **What the assistant returned:** Correctly instructed the user to report the lost laptop to IT Support within 24 hours and noted remote lock/wipe, **but added** *"and you must also report the theft to the police and share the police report reference with IT."*
- **Root cause:** The model summarized the entire paragraph rather than applying conditional logic to distinguish *lost* from *stolen* (theft). Because the core answer and citation were right while one clause over-applied a theft-specific rule, I graded Q7 honestly as **`partially_correct`**.

---

## 3. Known Limitations

1. **Dense-only retrieval bias on exact keywords and policy codes:** `all-MiniLM-L6-v2` is fast and portable on CPU, but pure dense embeddings can under-rank exact terms (e.g., policy codes like `FIN-01`, `PeopleHub`, `Spendly`, or numeric thresholds) compared to semantic overlap.
2. **Compound / multi-hop scaling:** Raising `top_k` from 5 to 7 solved Q11 on a 48-chunk corpus, but as a policy library grows to hundreds of documents, simply increasing `top_k` adds noise and degrades LLM precision ("lost in the middle").
3. **Subtle conditional reasoning (Q7 failure class):** Small/fast prompts without explicit instruction to check conditional qualifiers ("only if stolen", "after probation", "above NGN 50,000") can occasionally over-include adjacent sentences from the same chunk.
4. **In-memory startup indexing:** Re-embedding 48 chunks takes ~1–2 seconds on startup, which is ideal for a small static dataset, but does not scale to large, frequently updated document repositories.
5. **Minimal observability:** Errors and dropped citations are logged locally via Python `logging`, without persistent trace storage, token-cost dashboards, or automated regression tracking.

---

## 4. What I Would Improve Next

1. **Hybrid Search (BM25 + Dense Vector) + Cross-Encoder Reranking:** Combine keyword search (BM25) with ChromaDB cosine retrieval via Reciprocal Rank Fusion (RRF), then rerank top-15 candidates down to top-5 with a lightweight cross-encoder. This directly fixes keyword/currency crowding (Q11's root cause) at larger corpus sizes.
2. **Stronger Prompt Guidance on Conditional Rules & Targeted Eval Cases:** Add an explicit prompt rule instructing the model to check conditional applicability (e.g., lost vs. stolen, domestic vs. international, probation vs. permanent) and expand the evaluation set with adversarial edge cases (near-miss questions, prompt-injection inputs, and multi-condition policies).
3. **Query Decomposition for Complex Multi-Part Questions:** For queries containing multiple distinct sub-questions, split into sub-queries before retrieval and deduplicate retrieved chunks — while monitoring added latency against the 60-second SLA.
4. **Production Storage & Observability:** Move document ingestion to an offline pipeline writing into a persistent vector database (e.g., Chroma `HttpClient` or Qdrant/pgvector), add structured tracing (LangFuse or OpenTelemetry) to log retrieved chunks, similarity scores, latency, and token usage per request, and evaluate **Prompt Caching** whenever a static policy corpus stays small (<10k tokens).