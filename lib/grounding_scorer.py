"""RAG grounding-rate scoring functions -- testable in isolation.

Per the integration spec methodology paragraph (RAG grounding rate):

  - Decline detection. A response whose `answer` field equals the canonical
    decline string is excluded from the denominator.
  - Grounded detection. A non-decline response is grounded iff (a) at least
    one citation is present AND (b) every cited chunk_id is in the candidate
    set read from the response's `retrieved` field for the same question.

The split between this module and eval_rag.py exists so the scoring logic is
unit-testable.
"""
from typing import Iterable, Sequence, Tuple


DECLINE_STRING = "I cannot answer this from the available sources."


def is_decline(response: dict) -> bool:
    """Return True iff `response.answer` is exactly the canonical decline string.

    Case-sensitive, punctuation-sensitive, exact-match.
    """
    return response.get("answer") == DECLINE_STRING


def _chunk_id(item) -> str:
    """Extract chunk_id from either a dict citation/retrieved item or a raw string."""
    if isinstance(item, dict):
        return str(item.get("chunk_id", ""))
    return str(item)


def is_grounded(response: dict, candidate_ids: Iterable[str]) -> bool:
    """Return True iff the response satisfies the two grounding conditions.

    (a) response.citations has length >= 1.
    (b) every chunk_id in response.citations is in candidate_ids.
    """
    citations = response.get("citations", []) or []

    if not citations:
        return False

    candidate_id_set = {str(candidate_id) for candidate_id in candidate_ids}
    citation_ids = [_chunk_id(citation) for citation in citations]

    return all(citation_id in candidate_id_set for citation_id in citation_ids)


def score_response(response: dict) -> Tuple[bool, bool]:
    """Return (answered, grounded) for one RAG response.

    answered=False means the response is a canonical decline and should be
    excluded from the denominator.
    """
    if is_decline(response):
        return False, False

    retrieved = response.get("retrieved", []) or []
    candidate_ids = [_chunk_id(item) for item in retrieved]

    grounded = is_grounded(response, candidate_ids)

    return True, grounded


def compute_grounding_rate(responses: Sequence[dict]) -> Tuple[int, int, float]:
    """Return (grounded_count, answered_count, grounding_rate).

    Declines are excluded from answered_count.
    """
    grounded_count = 0
    answered_count = 0

    for response in responses:
        answered, grounded = score_response(response)

        if not answered:
            continue

        answered_count += 1

        if grounded:
            grounded_count += 1

    grounding_rate = grounded_count / answered_count if answered_count else 0.0

    return grounded_count, answered_count, grounding_rate