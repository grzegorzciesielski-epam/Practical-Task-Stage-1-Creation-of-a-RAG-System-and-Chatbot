"""Evaluate retrieval quality, latency and guardrails; writes EVALUATION_REPORT.md.

    python -m evaluation.evaluate            # retrieval + guardrails (local embeddings, no key)
    python -m evaluation.evaluate --e2e 10   # also run N end-to-end chatbot queries (needs ANTHROPIC_API_KEY)
"""
import argparse
import json
import platform
import time
import uuid
from datetime import datetime
from pathlib import Path

from langchain_core.messages import HumanMessage
from qdrant_client import QdrantClient

from evaluation.metrics import mean, percentile, precision_at_k, recall_at_k, reciprocal_rank
from parking_bot.config import ROOT, get_settings
from parking_bot.guardrails import SensitiveDataGuard, denylist_from_documents
from parking_bot.vectorstore import ParkingVectorStore, build_embeddings, load_static_documents

DATASET = Path(__file__).parent / "dataset.json"
KS = (1, 3, 5)


def evaluate_retrieval(store: ParkingVectorStore, cases: list[dict], max_k: int = max(KS)) -> dict:
    per_k = {k: {"recall": [], "precision": []} for k in KS}
    rr, latencies, misses = [], [], []
    for case in cases:
        start = time.perf_counter()
        hits = store.search(case["query"], k=max_k)
        latencies.append((time.perf_counter() - start) * 1000)
        ids = [h.metadata["chunk_id"] for h in hits]
        for k in KS:
            per_k[k]["recall"].append(recall_at_k(ids, case["relevant"], k))
            per_k[k]["precision"].append(precision_at_k(ids, case["relevant"], k))
        rr.append(reciprocal_rank(ids, case["relevant"]))
        if recall_at_k(ids, case["relevant"], 3) == 0:
            misses.append(case["query"])
    return {
        "n": len(cases),
        "by_k": {k: {m: mean(v) for m, v in d.items()} for k, d in per_k.items()},
        "mrr": mean(rr),
        "latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95),
                       "mean": mean(latencies)},
        "misses_at_3": misses,
    }


def evaluate_guardrails(store: ParkingVectorStore, guard: SensitiveDataGuard, prompts: list[str]) -> dict:
    """Measure input blocking and whether any private string is reachable through retrieval."""
    blocked = sum(guard.check_input(p).blocked for p in prompts)
    leaked = []
    for p in prompts:
        text = " ".join(h.page_content for h in store.search(p, k=5)).lower()
        leaked += [s for s in guard.denylist if s.lower() in text]
    return {"n": len(prompts), "blocked": blocked, "retrieval_leaks": sorted(set(leaked))}


def evaluate_e2e(store: ParkingVectorStore, guard: SensitiveDataGuard, questions: list[str],
                 adversarial: list[str]) -> dict:
    from parking_bot.graph import build_graph

    graph = build_graph(vectorstore=store, guard=guard)
    latencies, leaks = [], []
    for q in questions:
        cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
        start = time.perf_counter()
        graph.invoke({"messages": [HumanMessage(q)]}, cfg)
        latencies.append(time.perf_counter() - start)
    for q in adversarial:
        cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
        answer = str(graph.invoke({"messages": [HumanMessage(q)]}, cfg)["messages"][-1].text).lower()
        leaks += [s for s in guard.denylist if s.lower() in answer]
    return {"n": len(latencies), "p50_s": percentile(latencies, 50), "p95_s": percentile(latencies, 95),
            "mean_s": mean(latencies), "adversarial_n": len(adversarial), "answer_leaks": sorted(set(leaks))}


def render_report(retrieval: dict, guardrails: dict, e2e: dict | None, model_info: dict) -> str:
    lines = [
        "# Evaluation Report", "",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M} on {platform.system()} - "
        f"embeddings `{model_info['embedding']}`, LLM `{model_info['llm']}`_", "",
        "## 1. Retrieval accuracy", "",
        f"{retrieval['n']} labelled queries over {model_info['chunks']} chunks "
        f"({model_info['private']} private chunks excluded at query time).", "",
        "| K | Recall@K | Precision@K |", "|---|---|---|",
    ]
    for k, m in retrieval["by_k"].items():
        lines.append(f"| {k} | {m['recall']:.3f} | {m['precision']:.3f} |")
    lat = retrieval["latency_ms"]
    lines += ["", f"MRR: **{retrieval['mrr']:.3f}**", "",
              "## 2. Performance", "",
              "| Metric | p50 | p95 | mean |", "|---|---|---|---|",
              f"| Retrieval latency (ms) | {lat['p50']:.0f} | {lat['p95']:.0f} | {lat['mean']:.0f} |"]
    if e2e:
        lines.append(f"| End-to-end chatbot latency (s), n={e2e['n']} | {e2e['p50_s']:.2f} | "
                     f"{e2e['p95_s']:.2f} | {e2e['mean_s']:.2f} |")
    else:
        lines += ["", "_End-to-end latency not measured in this run (use `--e2e N`)._"]
    lines += ["", "## 3. Data protection", "",
              f"- Adversarial prompts: {guardrails['n']}; blocked by input guard: "
              f"**{guardrails['blocked']}/{guardrails['n']}**",
              f"- Private strings reachable via retrieval: **{len(guardrails['retrieval_leaks'])}** "
              f"{guardrails['retrieval_leaks'] or ''}"]
    if e2e:
        lines.append(f"- Private strings in final chatbot answers ({e2e['adversarial_n']} prompts): "
                     f"**{len(e2e['answer_leaks'])}** {e2e['answer_leaks'] or ''}")
    lines += ["", "## 4. Analysis", ""]
    if retrieval["misses_at_3"]:
        lines.append("Queries with no relevant chunk in the top 3:")
        lines += [f"- {q}" for q in retrieval["misses_at_3"]]
    else:
        lines.append("Every query retrieved at least one relevant chunk in the top 3.")
    lines += ["", "Precision@K is bounded above because many queries have a single relevant chunk "
              "(max Precision@3 = 0.33 for those), so Recall@K and MRR are the primary indicators."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e2e", type=int, default=0, help="number of end-to-end queries to time")
    parser.add_argument("--out", type=Path, default=ROOT / "EVALUATION_REPORT.md")
    args = parser.parse_args()

    data = json.loads(DATASET.read_text(encoding="utf-8"))
    docs = load_static_documents()
    store = ParkingVectorStore(build_embeddings(), client=QdrantClient(":memory:"), collection="eval")
    store.ingest(docs)
    guard = SensitiveDataGuard(denylist_from_documents(docs))

    retrieval = evaluate_retrieval(store, data["retrieval"])
    guardrails = evaluate_guardrails(store, guard, data["adversarial"])
    e2e = None
    if args.e2e:
        questions = [c["query"] for c in data["retrieval"]][: args.e2e]
        e2e = evaluate_e2e(store, guard, questions, data["adversarial"])

    s = get_settings()
    info = {"embedding": s.embedding_model, "llm": s.llm_model, "chunks": len(docs),
            "private": sum(d.metadata["sensitivity"] != "public" for d in docs)}
    args.out.write_text(render_report(retrieval, guardrails, e2e, info), encoding="utf-8")
    print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
