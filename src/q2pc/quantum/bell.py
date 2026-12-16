"""Bell states, Pauli operators and Bell measurements.

Convention of the paper (Section 2): for ``s = (u, v) in {0,1}^2``

    |g_{u,v}> = 2^{-1/2} sum_a (-1)^{v a} |a>_A |a XOR u>_B ,

so |g_{0,0}> = |Phi+>, |g_{0,1}> = |Phi->, |g_{1,0}> = |Psi+>, |g_{1,1}> = |Psi->.
``P_s = X^u Z^v``.  Register A belongs to the sender of a share and B to its
receiver.  Lemma 1 (Pauli action): ``(P_t (x) I)|g_s> = +-|g_{s XOR t}>``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from q2pc.crypto.amd import BellIndex
from q2pc.quantum.simulator import QuantumSystem, Qubit

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def pauli(s: BellIndex) -> np.ndarray:
    """P_s = X^u Z^v."""
    u, v = s
    return np.linalg.matrix_power(X, u) @ np.linalg.matrix_power(Z, v)


def bell_vector(s: BellIndex) -> np.ndarray:
    """|g_s> as a vector on (A, B), A the most significant qubit."""
    u, v = s
    vec = np.zeros(4, dtype=complex)
    for a in (0, 1):
        vec[2 * a + (a ^ u)] += (-1) ** (v * a)
    return vec / np.sqrt(2)


BELL_INDICES: tuple[BellIndex, ...] = ((0, 0), (0, 1), (1, 0), (1, 1))

#: Columns are |g_{0,0}>, |g_{0,1}>, |g_{1,0}>, |g_{1,1}>; outcome m <-> BELL_INDICES[m].
BELL_BASIS = np.stack([bell_vector(s) for s in BELL_INDICES], axis=1)


def prepare_bell(system: QuantumSystem, s: BellIndex = (0, 0)) -> tuple[Qubit, Qubit]:
    """Prepare |g_s> and return the handles (A, B)."""
    a, b = system.alloc_state(bell_vector(s), 2)
    return a, b


def prepare_bell_string(system: QuantumSystem, indices: Sequence[BellIndex]) -> list[tuple[Qubit, Qubit]]:
    """Prepare |g_c> = (x)_k |g_{c_k}> on L pairs."""
    return [prepare_bell(system, s) for s in indices]


def prepare_epr_string(system: QuantumSystem, L: int) -> list[tuple[Qubit, Qubit]]:
    """Prepare |Phi+>^{(x)L}."""
    return [prepare_bell(system, (0, 0)) for _ in range(L)]


def apply_pauli(system: QuantumSystem, qubit: Qubit, s: BellIndex) -> None:
    if s != (0, 0):
        system.apply(pauli(s), [qubit])


def apply_pauli_string(system: QuantumSystem, qubits: Sequence[Qubit], indices: Sequence[BellIndex]) -> None:
    """Apply P_s = (x)_k P_{s_k} to the qubits (one per pair)."""
    if len(qubits) != len(indices):
        raise ValueError("length mismatch")
    for q, s in zip(qubits, indices):
        apply_pauli(system, q, s)


def bell_measure(system: QuantumSystem, a: Qubit, b: Qubit) -> BellIndex:
    """Measure (A, B) in the Bell basis and return the Bell index."""
    return BELL_INDICES[system.measure([a, b], BELL_BASIS)]


def bell_measure_string(system: QuantumSystem, pairs: Sequence[tuple[Qubit, Qubit]]) -> list[BellIndex]:
    return [bell_measure(system, a, b) for a, b in pairs]
