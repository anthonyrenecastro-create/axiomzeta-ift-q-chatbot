# Quantum Integration

## Execution labels

- **Classical:** the normal chat route, retrieval scoring, and exact/greedy QUBO solvers run on CPUs.
- **Quantum-inspired:** no separate quantum-inspired optimization is currently exposed; classical scores are not labeled quantum.
- **Quantum simulation:** `solve_qaoa_aer` builds and runs an actual QAOA circuit using the local Qiskit Aer statevector simulator. This is a classical simulation of a quantum circuit, not hardware execution.
- **AWS Braket / QPU:** not implemented. The backend endpoint reports this as unavailable. No hardware tasks or cloud charges can be triggered from the application.
- **Classiq:** the existing optional code synthesizes a small Lorenz arithmetic prototype. It is not used for chatbot inference or QUBO solving and does not run a full manifold feedback loop.

## Context-selection QUBO

For binary decision variables $x_i$ selecting candidate evidence, utilities $u_i$, redundancy costs $r_{ij}$, and a requested selection cardinality $k$, the implementation minimizes

$$E(x) = -\sum_i u_i x_i + \lambda\left(\sum_i x_i-k\right)^2 + \sum_{i<j}r_{ij}x_ix_j.$$

The penalty enforces the requested cardinality. Inputs are bounded to 12 variables; exact enumeration is practical for these small cases. The greedy marginal-utility baseline is deterministic. QAOA is limited to 8 variables and uses a deterministic coarse angle grid, fixed seed, and configurable shots. Its measurements can violate the cardinality constraint; the returned sample is reported as measured rather than silently repaired.

Install with `pip install -e '.[qiskit]'`. `solve_qaoa_aer` reports execution mode, simulator name, qubit count, transpiled circuit depth, shots per parameter set, number of parameter sets, seed, measurements, objective, and elapsed wall time. This is an experimental solver comparison only; no advantage or cost claim follows from it.

## AWS and credentials

The `.env.example` includes the requested profile/region defaults as configuration placeholders. No Braket SDK adapter, task status retrieval, cancellation, budget enforcement, or device submission path currently exists. Do not enable or configure hardware expecting this version to submit work. A future adapter must require an explicit hardware flag and never use paid hardware as fallback.