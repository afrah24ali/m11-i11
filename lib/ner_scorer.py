"""NER scoring functions -- testable in isolation.

Per the integration spec methodology paragraph (NER F1): exact-match on
(entity_text, entity_label), micro-averaged across documents.

The split between this module and eval_ner.py exists so the scoring logic is
unit-testable without a live backend (see tests/test_learner_methodology.py
and the autograder's test_ner_scorer_micro_f1).
"""
from typing import Dict, List, Sequence, Tuple


def score_document(predictions: Sequence[dict], gold: Sequence[dict]) -> Tuple[int, int, int]:
    """Return (tp, fp, fn) for one document.

    A prediction matches a gold entity iff entity_text AND entity_label are
    equal (string equality on both fields). Each gold entity matches at most
    one prediction; each prediction matches at most one gold entity.
    """
    tp = 0
    fp = 0
    fn = 0

    # Track which gold entities have been matched to avoid double-counting.
    matched_gold_indices = set()

    for pred in predictions:
        match_found = False
        for i, gold_entity in enumerate(gold):
            if i in matched_gold_indices:
                continue  # This gold entity has already been matched.

            if (
                pred.get("entity_text") == gold_entity.get("entity_text")
                and pred.get("entity_label") == gold_entity.get("entity_label")
            ):
                tp += 1
                matched_gold_indices.add(i)
                match_found = True
                break

        if not match_found:
            fp += 1

    fn = len(gold) - len(matched_gold_indices)

    return tp, fp, fn


def compute_micro_f1(
    predictions_by_doc: Dict[str, List[dict]],
    gold_by_doc: Dict[str, List[dict]],
) -> Tuple[float, float, float]:
    """Return (precision, recall, f1) micro-averaged across documents.

    Sum TP / FP / FN over all documents in the gold set, then compute.
    Edge cases per the methodology:
      - If TP + FP == 0, precision is 0.0.
      - If TP + FN == 0, recall is 0.0.
      - If both numerators are 0, F1 is 0.0 (not NaN).
    """
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for doc_id in gold_by_doc:
        tp, fp, fn = score_document(predictions_by_doc.get(doc_id, []), gold_by_doc[doc_id])
        total_tp += tp
        total_fp += fp
        total_fn += fn

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1        
