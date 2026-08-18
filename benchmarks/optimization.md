# Tool Workflow Cache Optimization

Local Windows measurement, 200 requests at concurrency 20. The workload uses bounded
tool and risk queries and excludes external model-provider latency.

| Version | Throughput | P50 | P95 | P99 | Success rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Read JSONL on every tool call | 93.93 req/s | 207.61 ms | 239.32 ms | 264.65 ms | 100% |
| mtime-aware in-memory row cache | 503.65 req/s | 36.17 ms | 56.44 ms | 62.49 ms | 100% |

The cache improved throughput by 5.36x and reduced P95 latency by 76.4% for this
local workload. Results vary by machine and do not represent LLM latency.
