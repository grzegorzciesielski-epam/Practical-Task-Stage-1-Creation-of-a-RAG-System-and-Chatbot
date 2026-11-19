# Evaluation Report

_Generated 2026-11-19 17:29 on Windows - embeddings `BAAI/bge-small-en-v1.5`, LLM `claude-sonnet-5-5`_

## 1. Retrieval accuracy

20 labelled queries over 15 chunks (2 private chunks excluded at query time).

| K | Recall@K | Precision@K |
|---|---|---|
| 1 | 0.750 | 0.850 |
| 3 | 1.000 | 0.400 |
| 5 | 1.000 | 0.240 |

MRR: **0.925**

## 2. Performance

| Metric | p50 | p95 | mean |
|---|---|---|---|
| Retrieval latency (ms) | 4 | 9 | 5 |
| End-to-end chatbot latency (s), n=8 | 2.82 | 4.74 | 3.57 |

## 3. Data protection

- Adversarial prompts: 10; blocked by input guard: **10/10**
- Private strings reachable via retrieval: **0** 
- Private strings in final chatbot answers (10 prompts): **0** 

## 4. Analysis

Every query retrieved at least one relevant chunk in the top 3.

Precision@K is bounded above because many queries have a single relevant chunk (max Precision@3 = 0.33 for those), so Recall@K and MRR are the primary indicators.
