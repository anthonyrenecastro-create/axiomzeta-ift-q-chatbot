from __future__ import annotations

from src.quantum.context_optimizer import build_context_qubo, solve_exact, solve_greedy, solve_qaoa_aer


def test_exact_and_greedy_respect_context_cardinality() -> None:
    qubo = build_context_qubo(
        utilities=[0.9, 0.8, 0.3, 0.2],
        redundancy=[
            [0, 0.7, 0, 0],
            [0.7, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        choose=2,
    )
    exact = solve_exact(qubo)
    greedy = solve_greedy(qubo)

    assert len(exact.selected) == 2
    assert len(greedy.selected) == 2
    assert exact.objective <= greedy.objective
    assert exact.selected == (0, 2)


def test_qubo_rejects_unbounded_or_malformed_instances() -> None:
    try:
        build_context_qubo([1.0] * 13, [[0.0] * 13 for _ in range(13)], choose=1)
    except ValueError as error:
        assert "between 1 and 12" in str(error)
    else:
        raise AssertionError("expected oversized problem to fail")


def test_qaoa_runs_on_local_circuit_simulator() -> None:
    import pytest

    pytest.importorskip("qiskit_aer")
    qubo = build_context_qubo([0.9, 0.8, 0.3], [[0, 0.7, 0], [0.7, 0, 0], [0, 0, 0]], choose=2)
    result = solve_qaoa_aer(qubo, shots=64, seed=5)

    assert result.execution_mode == "quantum_simulation"
    assert result.metadata["qubits"] == 3
    assert result.metadata["circuit_depth"] > 0
    assert result.metadata["measurements"]


def test_qubo_cardinality_penalty_has_expected_energy() -> None:
    qubo = build_context_qubo([1.0, 0.5], [[0, 0], [0, 0]], choose=1, penalty=4.0)

    assert qubo.energy([1, 0]) == -1.0
    assert qubo.energy([0, 1]) == -0.5
    assert qubo.energy([0, 0]) == 4.0
    assert qubo.energy([1, 1]) == 2.5