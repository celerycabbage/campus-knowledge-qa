# Campus QA Offline Evaluation

> The bundled dataset is a deterministic development set derived from demo data; it is not a production benchmark.

## Retrieval ablation

| Retriever | Cases | Recall@1 | Recall@5 | MRR | P50 ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 200 | 0.9900 | 1.0000 | 0.9942 | 4.10 | 5.99 |
| BGE | 200 | 0.8950 | 0.9950 | 0.9427 | 8.35 | 9.82 |
| Fixed RRF | 200 | 0.9250 | 0.9950 | 0.9592 | 15.11 | 18.81 |
| Tuned fixed RRF | 200 | 0.9800 | 1.0000 | 0.9879 | 15.17 | 19.36 |
| Adaptive RRF | 200 | 0.9800 | 1.0000 | 0.9879 | 15.03 | 18.95 |

## Risk rules

- Cases: 10
- Accuracy: 1.0000
- Failures: 0
