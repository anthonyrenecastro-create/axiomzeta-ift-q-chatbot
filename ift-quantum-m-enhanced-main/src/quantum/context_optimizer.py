from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ContextQubo:
    utilities: tuple[float, ...]
    redundancy: tuple[tuple[float, ...], ...]
    choose: int
    penalty: float

    @property
    def size(self) -> int:
        return len(self.utilities)

    def energy(self, bits: Sequence[int]) -> float:
        if len(bits) != self.size:
            raise ValueError("bit vector length must match QUBO size")
        values = np.asarray(bits, dtype=int)
        if np.any((values != 0) & (values != 1)):
            raise ValueError("QUBO variables must be binary")
        energy = -float(np.dot(self.utilities, values))
        energy += self.penalty * (int(values.sum()) - self.choose) ** 2
        for left in range(self.size):
            for right in range(left + 1, self.size):
                energy += float(self.redundancy[left][right]) * values[left] * values[right]
        return energy


@dataclass(frozen=True)
class SolverResult:
    selected: tuple[int, ...]
    objective: float
    solver: str
    execution_mode: str
    elapsed_seconds: float
    metadata: dict[str, object]


def build_context_qubo(
    utilities: Sequence[float],
    redundancy: Sequence[Sequence[float]],
    choose: int,
    penalty: float | None = None,
) -> ContextQubo:
    size = len(utilities)
    if size == 0 or size > 12:
        raise ValueError("context QUBO size must be between 1 and 12")
    if not 1 <= choose <= size:
        raise ValueError("choose must be between 1 and the number of candidates")
    if len(redundancy) != size or any(len(row) != size for row in redundancy):
        raise ValueError("redundancy matrix must be square and match utilities")
    if any(not math.isfinite(float(value)) for value in utilities):
        raise ValueError("utilities must be finite")
    if any(not math.isfinite(float(value)) for row in redundancy for value in row):
        raise ValueError("redundancy values must be finite")
    normalized = tuple(
        tuple(max(0.0, float(redundancy[left][right])) for right in range(size))
        for left in range(size)
    )
    minimum_penalty = max(1.0, sum(abs(float(value)) for value in utilities) + sum(map(sum, normalized)))
    return ContextQubo(
        utilities=tuple(float(value) for value in utilities),
        redundancy=normalized,
        choose=choose,
        penalty=float(penalty if penalty is not None else minimum_penalty),
    )


def solve_exact(qubo: ContextQubo, max_variables: int = 20) -> SolverResult:
    if qubo.size > max_variables:
        raise ValueError(f"exact solver is limited to {max_variables} variables")
    started = time.perf_counter()
    best_bits: tuple[int, ...] | None = None
    best_energy = float("inf")
    for selected in itertools.combinations(range(qubo.size), qubo.choose):
        bits = tuple(int(index in selected) for index in range(qubo.size))
        energy = qubo.energy(bits)
        if energy < best_energy:
            best_bits, best_energy = bits, energy
    assert best_bits is not None
    return SolverResult(
        selected=tuple(index for index, bit in enumerate(best_bits) if bit),
        objective=best_energy,
        solver="exact_enumeration",
        execution_mode="classical",
        elapsed_seconds=time.perf_counter() - started,
        metadata={"candidate_subsets": sum(1 for _ in itertools.combinations(range(qubo.size), qubo.choose))},
    )


def solve_greedy(qubo: ContextQubo) -> SolverResult:
    started = time.perf_counter()
    selected: list[int] = []
    remaining = set(range(qubo.size))
    while len(selected) < qubo.choose:
        best_index = min(
            remaining,
            key=lambda index: (
                -qubo.utilities[index]
                + sum(qubo.redundancy[min(index, other)][max(index, other)] for other in selected),
                index,
            ),
        )
        selected.append(best_index)
        remaining.remove(best_index)
    bits = tuple(int(index in selected) for index in range(qubo.size))
    return SolverResult(
        selected=tuple(sorted(selected)),
        objective=qubo.energy(bits),
        solver="greedy_marginal_utility",
        execution_mode="classical",
        elapsed_seconds=time.perf_counter() - started,
        metadata={"candidate_subsets": None},
    )


def solve_qaoa_aer(
    qubo: ContextQubo,
    shots: int = 1024,
    seed: int = 7,
    layers: int = 1,
) -> SolverResult:
    """Run a shallow QAOA circuit on the local Qiskit Aer statevector simulator.

    A deterministic coarse parameter grid selects circuit angles by estimated
    expected QUBO energy. This is an experiment, not an advantage claim.
    """
    if qubo.size > 8:
        raise ValueError("QAOA simulator is limited to 8 context candidates")
    if not 1 <= shots <= 10000 or not 1 <= layers <= 2:
        raise ValueError("shots must be 1..10000 and layers must be 1..2")
    try:
        from qiskit import QuantumCircuit, transpile
        from qiskit_aer import AerSimulator
    except ImportError as error:
        raise RuntimeError("Install the optional simulator with `pip install .[qiskit]`.") from error

    started = time.perf_counter()
    linear = -np.asarray(qubo.utilities, dtype=float)
    quadratic = np.zeros((qubo.size, qubo.size), dtype=float)
    for left in range(qubo.size):
        for right in range(left + 1, qubo.size):
            quadratic[left, right] = qubo.redundancy[left][right] + 2 * qubo.penalty
    linear += qubo.penalty * (1 - 2 * qubo.choose)

    z_coefficients = -linear / 2.0
    zz_coefficients: list[tuple[int, int, float]] = []
    for left in range(qubo.size):
        z_coefficients[left] -= quadratic[left, left] / 2
        for right in range(left + 1, qubo.size):
            coefficient = quadratic[left, right] / 4
            z_coefficients[left] -= coefficient
            z_coefficients[right] -= coefficient
            if coefficient:
                zz_coefficients.append((left, right, coefficient))

    backend = AerSimulator(method="statevector", seed_simulator=seed)
    best_energy = float("inf")
    best_counts: dict[str, int] = {}
    best_angles: tuple[float, ...] = ()
    angles = np.linspace(0.15, 2.85, 4)
    for parameters in itertools.product(angles, repeat=2 * layers):
        circuit = QuantumCircuit(qubo.size, qubo.size)
        circuit.h(range(qubo.size))
        for layer in range(layers):
            gamma, beta = parameters[2 * layer : 2 * layer + 2]
            for index, coefficient in enumerate(z_coefficients):
                if coefficient:
                    circuit.rz(2 * gamma * coefficient, index)
            for left, right, coefficient in zz_coefficients:
                circuit.rzz(2 * gamma * coefficient, left, right)
            circuit.rx(2 * beta, range(qubo.size))
        circuit.measure(range(qubo.size), range(qubo.size))
        compiled = transpile(circuit, backend, seed_transpiler=seed)
        counts = backend.run(compiled, shots=shots, seed_simulator=seed).result().get_counts()
        expected = 0.0
        total = sum(counts.values())
        for bitstring, count in counts.items():
            bits = tuple(int(bitstring[qubo.size - 1 - index]) for index in range(qubo.size))
            expected += qubo.energy(bits) * count / total
        if expected < best_energy:
            best_energy = expected
            best_counts = counts
            best_angles = tuple(float(value) for value in parameters)

    best_bitstring = max(best_counts, key=best_counts.get)
    selected_bits = tuple(int(best_bitstring[qubo.size - 1 - index]) for index in range(qubo.size))
    selected = tuple(index for index, bit in enumerate(selected_bits) if bit)
    depth = int(compiled.depth())
    return SolverResult(
        selected=selected,
        objective=qubo.energy(selected_bits),
        solver="qaoa_qiskit_aer",
        execution_mode="quantum_simulation",
        elapsed_seconds=time.perf_counter() - started,
        metadata={
            "simulator": "Qiskit Aer statevector simulator",
            "qubits": qubo.size,
            "circuit_depth": depth,
            "shots_per_parameter_set": shots,
            "parameter_sets": len(angles) ** (2 * layers),
            "seed": seed,
            "angles": best_angles,
            "circuit_operations": {str(name): int(count) for name, count in compiled.count_ops().items()},
            "measurements": best_counts,
        },
    )