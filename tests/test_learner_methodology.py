"""YOUR tests for the evaluation methodology helpers.

Per the integration guide, write at least 3 substantive tests against the
scorer helpers in `lib/`. At least 1 assertion per test. The autograder
enforces the structure via AST.
"""
from lib import ner_scorer
from lib.cypher_normalizer import normalize_cypher
from lib.grounding_scorer import compute_grounding_rate, DECLINE_STRING, is_decline


def test_ner_scorer_micro_f1_numeric_values():
    gold = {
        "doc1": [{"entity_text": "Jordan", "entity_label": "LOC"}],
        "doc2": [{"entity_text": "Afrah", "entity_label": "PER"}],
        "doc3": [{"entity_text": "Amman", "entity_label": "LOC"}],
    }

    perfect_predictions = {
        "doc1": [{"entity_text": "Jordan", "entity_label": "LOC"}],
        "doc2": [{"entity_text": "Afrah", "entity_label": "PER"}],
        "doc3": [{"entity_text": "Amman", "entity_label": "LOC"}],
    }

    disjoint_predictions = {
        "doc1": [{"entity_text": "Python", "entity_label": "ORG"}],
        "doc2": [{"entity_text": "Docker", "entity_label": "ORG"}],
        "doc3": [{"entity_text": "Neo4j", "entity_label": "ORG"}],
    }

    assert ner_scorer.compute_micro_f1(perfect_predictions, gold)[2] == 1.0
    assert ner_scorer.compute_micro_f1(disjoint_predictions, gold)[2] == 0.0

    disjoint_predictions = {
        "doc1": [{"entity_text": "Python", "entity_label": "ORG"}],
        "doc2": [{"entity_text": "Docker", "entity_label": "ORG"}],
        "doc3": [{"entity_text": "Neo4j", "entity_label": "ORG"}],
    }

    precision, recall, f1 = ner_scorer.compute_micro_f1(disjoint_predictions, gold)

    assert f1 == 0.0


def test_cypher_normalizer_collapses_whitespace_and_keywords():
    raw = "match   (p:Paper)   where p.year = 2023   return   p.title   order   by p.title   limit 5"
    expected = "MATCH (p:Paper) WHERE p.year = 2023 RETURN p.title ORDER BY p.title LIMIT 5"

    assert normalize_cypher(raw) == expected


def test_grounding_rate_excludes_declines_from_denominator():
    answered_items = [
        {
            "answer": "Answer from source.",
            "retrieved": [{"chunk_id": f"chunk-{i}"}],
            "citations": [{"chunk_id": f"chunk-{i}"}],
        }
        for i in range(10)
    ]

    declined_items = [
        {
            "answer": DECLINE_STRING,
            "retrieved": [{"chunk_id": f"declined-{i}"}],
            "citations": [],
        }
        for i in range(5)
    ]

    grounded, answered, rate = compute_grounding_rate(answered_items + declined_items)

    assert grounded == 10
    assert answered == 10
    assert rate == 1.0


def test_grounding_scorer_detects_canonical_decline_only():
    assert is_decline({"answer": DECLINE_STRING}) is True
    assert is_decline({"answer": "I cannot answer this from sources."}) is False