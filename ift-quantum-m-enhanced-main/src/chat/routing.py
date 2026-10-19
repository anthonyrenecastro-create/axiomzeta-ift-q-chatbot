from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.spatial import Delaunay, QhullError
from scipy.sparse.csgraph import dijkstra

from src.manifold.invariants import Invariants, compute_invariants
from src.manifold.mesh import adjacency_from_faces
from src.topology.surgery import attempt_state_driven_surgery


@dataclass(frozen=True)
class ContextItem:
    id: str
    text: str
    source: str = "conversation"
    confidence: float = 1.0


@dataclass(frozen=True)
class RouteResult:
    selected: tuple[ContextItem, ...]
    baseline: tuple[ContextItem, ...]
    invariants: Invariants
    surgery_accepted: bool
    route_scores: tuple[tuple[str, float], ...]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _embed(text: str, dimensions: int = 96) -> np.ndarray:
    vector = np.zeros(dimensions, dtype=float)
    tokens = _tokens(text)
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % dimensions
        vector[index] += 1.0 if digest[4] & 1 else -1.0
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def _project_to_mesh(embeddings: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    if len(embeddings) < 3:
        return np.zeros((len(embeddings), 2), dtype=float), []

    centered = embeddings - embeddings.mean(axis=0)
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ right_vectors[:2].T
    if len(singular_values) < 2 or singular_values[1] < 1e-10:
        angles = np.linspace(0, 2 * np.pi, len(embeddings), endpoint=False)
        projected = np.column_stack((np.cos(angles), np.sin(angles)))
    else:
        projected /= max(float(np.max(np.abs(projected))), 1e-12)
        projected += np.arange(len(projected))[:, None] * np.array([1e-8, 3e-8])

    try:
        faces = [tuple(map(int, face)) for face in Delaunay(projected).simplices]
    except QhullError:
        angles = np.linspace(0, 2 * np.pi, len(embeddings), endpoint=False)
        projected = np.column_stack((np.cos(angles), np.sin(angles)))
        faces = [tuple(map(int, face)) for face in Delaunay(projected).simplices]
    return projected, faces


def _edge_objective(points: np.ndarray, faces: Sequence[tuple[int, int, int]]) -> float:
    edges: set[tuple[int, int]] = set()
    for a, b, c in faces:
        edges.update((tuple(sorted((a, b))), tuple(sorted((b, c))), tuple(sorted((c, a)))))
    return float(sum(np.sum((points[a] - points[b]) ** 2) for a, b in edges))


def _route(
    items: Sequence[ContextItem],
    query_embedding: np.ndarray,
    embeddings: np.ndarray,
    points: np.ndarray,
    faces: Sequence[tuple[int, int, int]],
    budget_tokens: int,
) -> tuple[list[int], dict[int, float], Invariants]:
    count = len(items)
    relevance = np.clip(embeddings @ query_embedding, 0.0, 1.0)
    invariants = compute_invariants(count, faces)
    adjacency = adjacency_from_faces(count, faces)
    weights = np.full((count, count), np.inf, dtype=float)
    np.fill_diagonal(weights, 0.0)
    for source, neighbors in enumerate(adjacency):
        for target in neighbors:
            semantic_distance = 1.0 - float(np.clip(embeddings[source] @ embeddings[target], -1, 1))
            geometric_distance = float(np.linalg.norm(points[source] - points[target]))
            weights[source, target] = semantic_distance + geometric_distance * 0.05 + 1e-6

    anchor = int(np.argmax(relevance))
    distances = dijkstra(weights, directed=False, indices=anchor)
    finite = distances[np.isfinite(distances)]
    scale = float(finite.max()) if finite.size and finite.max() > 0 else 1.0
    scores: dict[int, float] = {}
    for index, item in enumerate(items):
        route_closeness = 1.0 - min(float(distances[index]) / scale, 1.0)
        scores[index] = (
            0.70 * float(relevance[index])
            + 0.20 * route_closeness
            + 0.10 * float(np.clip(item.confidence, 0.0, 1.0))
        )

    selected: list[int] = []
    used_tokens = 0
    for index in sorted(scores, key=lambda item_index: (-scores[item_index], item_index)):
        item_tokens = max(1, len(_tokens(items[index].text)))
        if used_tokens + item_tokens <= budget_tokens:
            selected.append(index)
            used_tokens += item_tokens
    return selected, scores, invariants


def select_context(
    query: str,
    items: Sequence[ContextItem],
    budget_tokens: int = 512,
    seed: int = 0,
) -> RouteResult:
    """Rank evidence using mesh geodesics and compare against relevance-only ranking.

    The 2D mesh coordinates are a PCA projection of deterministic token-hash vectors.
    Edge weights combine semantic distance and geometric distance. Surgery minimizes
    total squared mesh-edge length and uses the existing topology-preservation checks.
    Route selection gives 20% weight to mesh-path closeness from the most relevant
    item, making the manifold path an actual retrieval signal.
    """
    if budget_tokens < 1:
        raise ValueError("budget_tokens must be positive")
    if not items:
        return RouteResult((), (), compute_invariants(0, []), False, ())

    embeddings = np.vstack([_embed(item.text) for item in items])
    query_embedding = _embed(query)
    points, faces = _project_to_mesh(embeddings)

    if len(items) >= 4 and faces:
        rng = np.random.default_rng(seed)
        baseline_invariants = compute_invariants(len(items), faces)
        updated_faces, accepted, _, _, _ = attempt_state_driven_surgery(
            points=points,
            faces=list(faces),
            baseline_invariants=baseline_invariants,
            attempts=max(1, len(faces)),
            rng=rng,
            objective_fn=lambda candidate: _edge_objective(points, candidate),
        )
        faces = updated_faces
    else:
        accepted = False

    selected_indices, scores, invariants = _route(
        items, query_embedding, embeddings, points, faces, budget_tokens
    )
    relevance = embeddings @ query_embedding
    baseline_indices: list[int] = []
    used_tokens = 0
    for index in sorted(range(len(items)), key=lambda item_index: (-relevance[item_index], item_index)):
        item_tokens = max(1, len(_tokens(items[index].text)))
        if used_tokens + item_tokens <= budget_tokens:
            baseline_indices.append(index)
            used_tokens += item_tokens

    return RouteResult(
        selected=tuple(items[index] for index in selected_indices),
        baseline=tuple(items[index] for index in baseline_indices),
        invariants=invariants,
        surgery_accepted=accepted,
        route_scores=tuple((items[index].id, scores[index]) for index in sorted(scores)),
    )