from __future__ import annotations

from src.chat.routing import ContextItem, select_context


def test_router_is_deterministic_and_respects_budget() -> None:
    items = [
        ContextItem("a", "The project uses adaptive simplicial manifold topology."),
        ContextItem("b", "Edge flips preserve Euler characteristic and boundary loops."),
        ContextItem("c", "Ollama streams language model responses locally."),
        ContextItem("d", "Quantum hardware execution is optional and costly."),
        ContextItem("e", "SQLite stores session messages with provenance."),
    ]

    first = select_context("How does topology surgery work?", items, budget_tokens=12, seed=4)
    second = select_context("How does topology surgery work?", items, budget_tokens=12, seed=4)

    assert [item.id for item in first.selected] == [item.id for item in second.selected]
    assert sum(len(item.text.split()) for item in first.selected) <= 12
    assert first.invariants.nonmanifold_edges == 0
    assert first.invariants.orientable


def test_empty_context_returns_empty_route() -> None:
    result = select_context("anything", [])
    assert result.selected == ()
    assert result.baseline == ()


def test_router_rejects_nonpositive_budget() -> None:
    try:
        select_context("query", [ContextItem("a", "text")], budget_tokens=0)
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("expected a nonpositive budget to fail")


def test_mesh_route_changes_selection_against_relevance_baseline() -> None:
    corpus = [
        "adaptive simplicial manifold edge flip preserves topology",
        "Euler characteristic connected components boundary loops",
        "Ollama streams local language model responses",
        "quantum circuit simulation uses shots and qubits",
        "SQLite memory stores provenance timestamps",
        "Gemini API retries bounded backoff",
        "context routing selects evidence by relevance",
        "mesh shortest paths influence retrieval candidates",
    ]
    items = [ContextItem(str(index), text) for index, text in enumerate(corpus)]

    result = select_context("topology edge flip mesh", items, budget_tokens=13, seed=3)

    assert [item.id for item in result.selected] != [item.id for item in result.baseline]