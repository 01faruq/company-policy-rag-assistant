import csv
import os
import time
from pathlib import Path

import httpx

API_URL = os.getenv("API_URL", "http://localhost:8000/ask")
QUESTIONS_PATH = Path("data/test_questions.csv")
RESULTS_PATH = Path("results.csv")

CSV_COLUMNS = [
    "id",
    "question",
    "answered",
    "answer",
    "citations",
    "outcome",
    "notes",
]


def format_citations(citations: list[dict]) -> str:
    """Format citations as 'doc_id#section;...' deduplicated while preserving order."""
    ordered_keys = dict.fromkeys(
        f"{c['doc_id']}#{c['section']}" for c in citations
    )
    return ";".join(ordered_keys)


def main() -> None:
    if not QUESTIONS_PATH.exists():
        raise FileNotFoundError(f"Missing questions file: {QUESTIONS_PATH}")

    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results: list[dict] = []
    latencies_ms: list[float] = []

    print(f"Running {len(rows)} evaluation questions against {API_URL}...\n")
    print("-" * 90)

    for row in rows:
        qid = (row.get("id") or row.get("question_id") or "").strip()
        question = (row.get("question") or "").strip()

        start = time.perf_counter()
        response = httpx.post(
            API_URL,
            json={"question": question},
            timeout=60.0,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        latencies_ms.append(latency_ms)

        response.raise_for_status()
        payload = response.json()

        answered = str(payload["answered"]).lower()
        answer = payload["answer"]
        citations_str = format_citations(payload.get("citations", []))

        results.append(
            {
                "id": qid,
                "question": question,
                "answered": answered,
                "answer": answer,
                "citations": citations_str,
                "outcome": "PENDING_REVIEW",
                "notes": "",
            }
        )

        print(
            f"[{qid}] ({latency_ms} ms) | answered={answered} | citations={citations_str or 'NONE'}"
        )
        print(f"  Q: {question}")
        print(f"  A: {answer}")
        print("-" * 90)

    with RESULTS_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    avg_ms = round(sum(latencies_ms) / len(latencies_ms), 1) if latencies_ms else 0.0
    print(f"\nSaved {len(results)} rows to {RESULTS_PATH}")
    print(
        f"Latency summary: avg={avg_ms} ms | min={min(latencies_ms)} ms | max={max(latencies_ms)} ms"
    )


if __name__ == "__main__":
    main()