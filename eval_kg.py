"""NL -> Cypher exact-match evaluation harness for the M11 Integration.

Methodology (NL -> Cypher exact-match -- post-normalization string equality):

Filter predictions to the question_ids in the gold fixture
(`data/kg_questions.json`). Normalize both predicted Cypher and gold Cypher
using `re.sub(r"\\s+", " ", s).strip()` (whitespace collapse + leading/trailing
strip), then uppercase the seven Cypher keywords MATCH, RETURN, WHERE,
OPTIONAL, WITH, LIMIT, ORDER BY in both strings using case-insensitive
substitution. Exact-match = the normalized predicted string equals the
normalized gold string. Aggregate as fraction of questions where exact-match
is True. Exclude from the denominator any question for which the `/kg/query`
endpoint returned HTTP 422 with `UnsupportedQueryError` (the W9B mapper's
documented "not supported by the bounded schema" response). Threshold floor:
exact-match >= 0.80. Tie-breaking: not applicable (the comparison is binary).

This methodology paragraph appears verbatim in the integration spec, the
learner Integration Task page, and this docstring -- per the Evaluation
Methodology Rule.
"""

import json
import os
from typing import Tuple

import httpx

from lib.cypher_normalizer import normalize_cypher


API_URL = os.environ.get("API_URL", "http://localhost:8000")
FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "data", "kg_questions.json")


def load_fixture():
    with open(FIXTURE_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def run() -> Tuple[float, list]:
    fixture = load_fixture()

    correct = 0
    supported_count = 0
    per_question_results = []

    for idx, item in enumerate(fixture, start=1):
        question_id = item.get("question_id", str(idx))
        question = item["question"]
        gold_cypher = item["gold_cypher"]

        response = httpx.post(f"{API_URL}/kg/query", json={"question": question}, timeout=30.0)

        if response.status_code == 422:
            per_question_results.append(
                {
                    "question_id": question_id,
                    "question": question,
                    "gold": gold_cypher,
                    "prediction": "",
                    "status": "excluded_422",
                    "passed": None,
                }
            )
            continue

        supported_count += 1

        if response.status_code >= 500:
            predicted_cypher = ""
            passed = False
            status = f"server_error_{response.status_code}"
        else:
            response.raise_for_status()
            payload = response.json()
            predicted_cypher = payload.get("cypher", "")
            passed = normalize_cypher(predicted_cypher) == normalize_cypher(gold_cypher)
            status = "answered"

        if passed:
            correct += 1

        per_question_results.append(
            {
                "question_id": question_id,
                "question": question,
                "gold": gold_cypher,
                "prediction": predicted_cypher,
                "status": status,
                "passed": passed,
            }
        )

    exact_match_rate = correct / supported_count if supported_count else 0.0

    return exact_match_rate, per_question_results


if __name__ == "__main__":
    exact_match_rate, rows = run()
    print(f"NL->Cypher EM: {exact_match_rate:.4f}")