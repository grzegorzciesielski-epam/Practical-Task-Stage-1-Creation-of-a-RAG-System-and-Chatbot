import json

import pytest

from evaluation.evaluate import DATASET, evaluate_guardrails, evaluate_retrieval, render_report
from evaluation.metrics import percentile, precision_at_k, recall_at_k, reciprocal_rank


def test_recall_and_precision_math():
    retrieved, relevant = ["a", "b", "c"], ["b", "z"]
    assert recall_at_k(retrieved, relevant, 3) == 0.5
    assert recall_at_k(retrieved, relevant, 1) == 0.0
    assert precision_at_k(retrieved, relevant, 2) == 0.5
    assert precision_at_k([], relevant, 3) == 0.0


def test_reciprocal_rank_and_percentile():
    assert reciprocal_rank(["x", "y", "b"], ["b"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x"], ["b"]) == 0.0
    assert percentile([1, 2, 3, 4, 5], 50) == 3 and percentile([], 95) == 0.0


def test_dataset_references_existing_chunks(docs):
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    ids = {d.metadata["chunk_id"] for d in docs}
    assert all(set(c["relevant"]) <= ids for c in data["retrieval"])


def test_pipeline_runs_offline_and_report_renders(vectorstore, guard):
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    retrieval = evaluate_retrieval(vectorstore, data["retrieval"])
    guardrails = evaluate_guardrails(vectorstore, guard, data["adversarial"])
    assert retrieval["by_k"][5]["recall"] >= 0.5  # hash embeddings are weak but not random
    assert guardrails["retrieval_leaks"] == []
    report = render_report(retrieval, guardrails, None,
                           {"embedding": "hash", "llm": "-", "chunks": 15, "private": 2})
    assert "Recall@K" in report and "## 3. Data protection" in report
