# Campus QA Offline Evaluation

> The bundled dataset is a deterministic development set derived from demo data; it is not a production benchmark.

## Retrieval ablation

| Retriever | Cases | Recall@1 | Recall@5 | MRR | P50 ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 400 | 0.9725 | 0.9975 | 0.9825 | 4.66 | 7.67 |
| BGE | 400 | 0.8700 | 0.9950 | 0.9229 | 8.23 | 9.56 |
| Fixed RRF | 400 | 0.9150 | 1.0000 | 0.9546 | 16.04 | 20.90 |
| Tuned fixed RRF | 400 | 0.9575 | 1.0000 | 0.9765 | 15.79 | 21.07 |
| Adaptive RRF | 400 | 0.9300 | 1.0000 | 0.9621 | 15.66 | 20.88 |

## Risk rules

Risk cases are not part of this retrieval-only suite.
