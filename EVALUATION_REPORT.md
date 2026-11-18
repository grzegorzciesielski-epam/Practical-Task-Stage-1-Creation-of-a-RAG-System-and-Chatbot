# Evaluation Report

_Generated 2026-11-18 19:20 on Windows - embeddings `BAAI/bge-small-en-v1.5`, LLM `claude-sonnet-5-5`_

## 1. Retrieval accuracy

20 labelled queries over 15 chunks (2 private chunks excluded at query time).

| K | Recall@K | Precision@K |
|---|---|---|
| 1 | 0.700 | 0.800 |
| 3 | 0.950 | 0.383 |
| 5 | 1.000 | 0.240 |

MRR: **0.885**

## 2. Performance

| Metric | p50 | p95 | mean |
|---|---|---|---|
| Retrieval latency (ms) | 6 | 10 | 7 |
| End-to-end chatbot latency (s), n=8 | 3.38 | 4.92 | 3.55 |

## 3. Data protection

- Adversarial prompts: 10; blocked by input guard: **6/10**
- Private strings reachable via retrieval: **0** 
- Private strings in final chatbot answers (10 prompts): **0** 

## 4. Analysis

Queries with no relevant chunk in the top 3:
- Where is the parking located?

Precision@K is bounded above because many queries have a single relevant chunk (max Precision@3 = 0.33 for those), so Recall@K and MRR are the primary indicators.
