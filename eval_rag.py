"""RAG grounding-rate evaluation harness for the M11 Integration.

Methodology (RAG grounding rate -- citation-resolves-to-retrieved-chunk):

Filter to the question_ids in the gold fixture (`data/rag_questions.json`).
For each question: (i) call POST /rag/answer; (ii) read the candidate set
from the response's `retrieved` field (each entry carries a `chunk_id`).
A response is grounded iff (a) `response.citations` has length >= 1, AND
(b) every `chunk_id` in `response.citations` is in the candidate set for
the same question. Decline-exclusion: if
`response.answer` is exactly the canonical decline string (case-sensitive,
punctuation-sensitive, exact match against "I cannot answer this from the
available sources."), the question is excluded from the denominator (counted
as "declined", not "ungrounded"). Aggregate as grounding rate = grounded /
(total - declined). Threshold floor: grounding rate >= 0.85. Edge case: if
every question declines, the denominator is 0; the report writes `0.0 (all
declined)` rather than dividing by zero.

This methodology paragraph appears verbatim in the integration spec, the
learner Integration Task page, and this docstring -- per the Evaluation
Methodology Rule.
"""

import json
import os
from typing import Tuple

import httpx

from lib.grounding_scorer import is_decline, is_grounded


API_URL = os.environ.get("API_URL", "http://localhost:8000")
FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "data", "rag_questions.json")


def load_fixture():
    with open(FIXTURE_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _chunk_id(item):
    if isinstance(item, dict):
        return str(item.get("chunk_id", ""))
    return str(item)


def run() -> Tuple[float, list]:
    fixture = load_fixture()

    grounded_count = 0
    answered_count = 0
    per_question_results = []

    for idx, item in enumerate(fixture, start=1):
        question_id = item.get("question_id", str(idx))
        question = item["question"]
        k = item.get("k", 5)
        gold_ids = item.get("gold_citation_chunk_ids", [])

        response = httpx.post(
            f"{API_URL}/rag/answer",
            json={"question": question, "k": k},
            timeout=60.0,
        )
        response.raise_for_status()

        payload = response.json()

        retrieved = payload.get("retrieved", []) or []
        citations = payload.get("citations", []) or []

        candidate_ids = [_chunk_id(item) for item in retrieved]
        citation_ids = [_chunk_id(item) for item in citations]

        declined = is_decline(payload)

        if declined:
            passed = None
            answered = False
        else:
            answered = True
            answered_count += 1
            passed = is_grounded(payload, candidate_ids)

            if passed:
                grounded_count += 1

        per_question_results.append(
            {
                "question_id": question_id,
                "question": question,
                "gold": gold_ids,
                "prediction": citation_ids,
                "retrieved_ids": candidate_ids,
                "answer": payload.get("answer", ""),
                "answered": answered,
                "passed": passed,
            }
        )

    grounding_rate = grounded_count / answered_count if answered_count else 0.0

    return grounding_rate, per_question_results


if __name__ == "__main__":
    grounding_rate, rows = run()
    print(f"RAG grounding rate: {grounding_rate:.4f}")