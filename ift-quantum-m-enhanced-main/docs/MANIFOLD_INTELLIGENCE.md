# Manifold Intelligence

`src/chat/routing.py` is an experimental semantic adapter, not a replacement for the original adaptive manifold simulation.

## Current adapter

1. Lowercase tokenization and deterministic BLAKE2-based signed hashing create 96-dimensional context/query vectors.
2. PCA projects context vectors into 2D. Delaunay triangulation creates a simplicial mesh; collinear/small inputs use deterministic fallbacks.
3. Edge adjacency comes from triangular faces. Mesh edges are weighted by semantic distance plus 0.05 times projected geometric distance.
4. The most query-relevant candidate anchors Dijkstra shortest paths. Context selection combines 70% query relevance, 20% normalized path closeness, and 10% clipped provenance confidence.
5. For at least four points, the original `attempt_state_driven_surgery` proposes flips. Its explicit objective minimizes total squared edge length; original invariant checks preserve Euler characteristic, connected components, boundary-loop count, orientability, and manifold edges.
6. Evidence is ranked under a word-count budget and compared against a relevance-only ranking on the same candidates.

The PCA/token-hash coordinates are a deterministic baseline, not semantic embeddings from a learned model. The weights and objective are exposed in source and are research choices, not established optimal values. Topology results are emitted for inspection; no improvement claim is made. Benchmarking must compare identical inputs and report paired route quality and uncertainty before drawing conclusions.