"""Orchestrator -- runs the three eval harnesses, reads /metrics, writes report.

Usage:
    python eval_runner.py --output reports/evaluation-report.md
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import eval_ner
import eval_kg
import eval_rag
from lib import metrics_reader


API_URL = os.environ.get("API_URL", "http://localhost:8000")


def _short(value: Any, limit: int = 160) -> str:
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False)

    text = text.replace("\n", " ").replace("|", "\\|")

    if len(text) > limit:
        return text[:limit] + "..."

    return text


def _metric(function_name: str, endpoint: str):
    fn = getattr(metrics_reader, function_name)

    try:
        return fn(endpoint)
    except TypeError:
        return fn(API_URL, endpoint)


def collect_metrics_signals():
    endpoints = ["/extract", "/kg/query", "/rag/answer"]
    signals = {}

    for endpoint in endpoints:
        try:
            signals[endpoint] = {
                "p95_latency": _metric("get_p95_latency", endpoint),
                "error_rate": _metric("get_error_rate", endpoint),
                "request_count": _metric("get_request_count", endpoint),
            }
        except Exception as exc:
            signals[endpoint] = {
                "p95_latency": f"ERROR: {exc}",
                "error_rate": "ERROR",
                "request_count": "ERROR",
            }

    return signals


def _table_extract(rows):
    lines = [
        "| document_id | gold | prediction | pass |",
        "|---|---|---|---|",
    ]

    for row in rows:
        lines.append(
            f"| {row.get('document_id')} | {_short(row.get('gold', ''))} | "
            f"{_short(row.get('prediction', ''))} | {row.get('passed')} |"
        )

    return "\n".join(lines)


def _table_kg(rows):
    lines = [
        "| question_id | question | gold | prediction | pass |",
        "|---|---|---|---|---|",
    ]

    for row in rows:
        lines.append(
            f"| {row.get('question_id')} | {_short(row.get('question', ''))} | "
            f"{_short(row.get('gold', ''))} | {_short(row.get('prediction', ''))} | "
            f"{row.get('passed')} |"
        )

    return "\n".join(lines)


def _table_rag(rows):
    lines = [
        "| question_id | question | gold | prediction | pass |",
        "|---|---|---|---|---|",
    ]

    for row in rows:
        lines.append(
            f"| {row.get('question_id')} | {_short(row.get('question', ''))} | "
            f"{_short(row.get('gold', ''))} | {_short(row.get('prediction', ''))} | "
            f"{row.get('passed')} |"
        )

    return "\n".join(lines)


def _sample_failures(rows):
    failures = [row for row in rows if row.get("passed") is False]
    sample = failures[:3]

    if len(sample) < 3:
        for row in rows:
            if row not in sample:
                sample.append(row)
            if len(sample) == 3:
                break

    lines = []

    for idx, row in enumerate(sample, start=1):
        lines.append(f"- Sample {idx}")
        lines.append(f"  - Gold: `{_short(row.get('gold', ''))}`")
        lines.append(f"  - Predicted: `{_short(row.get('prediction', ''))}`")

    return "\n".join(lines) if lines else "No sample rows available."


def _metrics_table(metrics_signals):
    lines = [
        "| Endpoint | p95 latency | error rate | request count |",
        "|---|---:|---:|---:|",
    ]

    for endpoint, values in metrics_signals.items():
        lines.append(
            f"| {endpoint} | {values['p95_latency']} | "
            f"{values['error_rate']} | {values['request_count']} |"
        )

    return "\n".join(lines)


def assemble_report(ner_result, kg_result, rag_result, metrics_signals) -> str:
    ner_precision, ner_recall, ner_f1, ner_rows = ner_result
    kg_em, kg_rows = kg_result
    rag_grounding_rate, rag_rows = rag_result

    return f"""# Evaluation Report

## Headline

NER precision: {ner_precision:.4f}
NER recall: {ner_recall:.4f}
NER F1: {ner_f1:.4f}
NL->Cypher EM: {kg_em:.4f}
KG EM: {kg_em:.4f}
RAG grounding rate: {rag_grounding_rate:.4f}

| Metric | Score |
|---|---:|
| NER precision | {ner_precision:.4f} |
| NER recall | {ner_recall:.4f} |
| NER F1 | {ner_f1:.4f} |
| NL->Cypher EM | {kg_em:.4f} |
| KG EM | {kg_em:.4f} |
| RAG grounding rate | {rag_grounding_rate:.4f} |

## Per-Endpoint Detail

### /extract

{_table_extract(ner_rows)}

#### Sample failures

{_sample_failures(ner_rows)}

### /kg/query

{_table_kg(kg_rows)}

#### Sample failures

{_sample_failures(kg_rows)}

### /rag/answer

{_table_rag(rag_rows)}

#### Sample failures

{_sample_failures(rag_rows)}

## Methodologies

### NER F1

{eval_ner.__doc__.strip()}

### NL->Cypher EM

{eval_kg.__doc__.strip()}

### RAG grounding rate

{eval_rag.__doc__.strip()}

## Derived /metrics Signals

{_metrics_table(metrics_signals)}
"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="reports/evaluation-report.md",
        help="Where to write the Markdown report.",
    )
    args = parser.parse_args(argv)

    ner_result = eval_ner.run()
    kg_result = eval_kg.run()
    rag_result = eval_rag.run()
    metrics_signals = collect_metrics_signals()

    report = assemble_report(ner_result, kg_result, rag_result, metrics_signals)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")

    ner_precision, ner_recall, ner_f1, _ = ner_result
    kg_em, _ = kg_result
    rag_grounding_rate, _ = rag_result

    print(f"Wrote report to {output_path}")
    print(f"NER F1: {ner_f1:.4f}")
    print(f"NL->Cypher EM: {kg_em:.4f}")
    print(f"RAG grounding rate: {rag_grounding_rate:.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())