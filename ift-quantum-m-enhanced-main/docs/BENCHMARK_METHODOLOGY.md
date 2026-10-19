# Benchmark Methodology

## Available comparison

The current context optimizer exposes exact enumeration and greedy marginal-utility solvers over one shared, bounded QUBO instance. Optional QAOA simulation consumes that same QUBO. The existing research harness in `src/experiments/benchmark.py` compares fixed and adaptive manifold runs; these are distinct experiments and should not be conflated with chatbot performance.

## Reproduction

Use fixed utilities/redundancy matrices and identical cardinality for each solver. Set the QAOA seed and shots explicitly. Record selected indices, QUBO energy, wall-clock execution time, circuit depth, and shot count. For each generated instance, pair solver results by instance ID and report distributions and uncertainty; include the exact solution as an optimality reference for supported small sizes. A single simulator run does not establish quantum advantage.

## Not yet measured

No LLM answer-correctness/hallucination dataset, retrieval precision/recall suite, controlled A/B/C/D chatbot harness, token/cost accounting, CPU/memory tracking, or confidence-interval report generator is included. Do not infer chatbot quality or financial savings from optimizer microbenchmarks. No benchmark results are fabricated or checked in.