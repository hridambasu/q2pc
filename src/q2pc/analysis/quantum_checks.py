"""Numerical checks of the quantum lemmas of Section 2.1.

* :func:`pauli_action_error` -- Lemma 1: (P_t (x) I)|g_s> = +-|g_{s XOR t}>.
* :func:`twirl_deviation` -- Lemma 2 (Bell twirl): for every operation of the
  sender on A (x) W followed by a Bell measurement of (A, B), the joint
  distribution of the error e = outcome XOR s and of the post-measurement
  state of W' does not depend on s.  Checked for arbitrary L and arbitrary
  Kraus operators, including ones that enlarge the side register.
* :func:`fresh_qubit_distribution` -- Appendix B.1: replacing a half by a
  fresh qubit yields each Bell outcome with probability 1/4.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import numpy as np

from q2pc.crypto.amd import BellIndex
from q2pc.quantum.bell import BELL_INDICES, bell_vector, pauli


def pauli_action_error() -> float:
    """max over s, t of min_sign || P_t|g_s> - sign |g_{s^t}> ||."""
    worst = 0.0
    for s, t in product(BELL_INDICES, BELL_INDICES):
        lhs = np.kron(pauli(t), np.eye(2)) @ bell_vector(s)
        target = bell_vector((s[0] ^ t[0], s[1] ^ t[1]))
        err = min(np.linalg.norm(lhs - target), np.linalg.norm(lhs + target))
        worst = max(worst, float(err))
    return worst


def _bell_string(s: Sequence[BellIndex]) -> np.ndarray:
    v = np.ones(1, dtype=complex)
    for sk in s:
        v = np.kron(v, bell_vector(sk))
    return v


def _reorder_pairs_to_blocks(vec: np.ndarray, L: int) -> np.ndarray:
    """(A1 B1 A2 B2 ...) -> (A1 ... AL B1 ... BL)."""
    t = vec.reshape([2] * (2 * L))
    perm = [2 * k for k in range(L)] + [2 * k + 1 for k in range(L)]
    return t.transpose(perm).reshape(-1)


def twirl_outcome_states(
    L: int,
    s: Sequence[BellIndex],
    kraus: Sequence[np.ndarray],
    omega: np.ndarray,
    w_out_dim: int,
) -> dict[tuple[BellIndex, ...], np.ndarray]:
    """Unnormalized post-measurement states of W' indexed by the error e.

    ``kraus`` are linear maps A (x) W -> A (x) W' (shape (2^L * dW', 2^L * dW)).
    """
    dA = 2**L
    dW = omega.shape[0]
    psi = _reorder_pairs_to_blocks(_bell_string(s), L)  # A-block then B-block
    # State |g_s>_{AB} |omega>_W arranged as (A, W, B).
    state = np.einsum("ab,w->awb", psi.reshape(dA, dA), omega)
    out: dict[tuple[BellIndex, ...], np.ndarray] = {}
    for e in product(BELL_INDICES, repeat=L):
        outcome = [(sk[0] ^ ek[0], sk[1] ^ ek[1]) for sk, ek in zip(s, e)]
        g = _reorder_pairs_to_blocks(_bell_string(outcome), L).reshape(dA, dA)
        rho = np.zeros((w_out_dim, w_out_dim), dtype=complex)
        for K in kraus:
            Kt = K.reshape(dA, w_out_dim, dA, dW)
            after = np.einsum("xyaw,awb->xyb", Kt, state)  # (A', W', B)
            proj = np.einsum("ab,ayb->y", g.conj(), after)  # <g_outcome|_{AB}
            rho += np.outer(proj, proj.conj())
        out[tuple(e)] = rho
    return out


def twirl_deviation(
    L: int,
    kraus: Sequence[np.ndarray],
    omega: np.ndarray,
    w_out_dim: int,
) -> float:
    """max over e, s, s' of || rho_e(s) - rho_e(s') ||_1; Lemma 2 says this is 0."""
    ref = twirl_outcome_states(L, [(0, 0)] * L, kraus, omega, w_out_dim)
    worst = 0.0
    for s in product(BELL_INDICES, repeat=L):
        cur = twirl_outcome_states(L, list(s), kraus, omega, w_out_dim)
        for e in ref:
            diff = ref[e] - cur[e]
            worst = max(worst, float(np.abs(np.linalg.eigvalsh((diff + diff.conj().T) / 2)).sum()))
    return worst


def random_kraus(d_in: int, d_out: int, n_ops: int, rng: np.random.Generator) -> list[np.ndarray]:
    """A random CPTP map with ``n_ops`` Kraus operators (Stinespring isometry)."""
    z = rng.normal(size=(d_out * n_ops, d_in)) + 1j * rng.normal(size=(d_out * n_ops, d_in))
    q, _ = np.linalg.qr(z)  # isometry d_in -> d_out * n_ops
    return [q[k * d_out : (k + 1) * d_out, :] for k in range(n_ops)]


def fresh_qubit_distribution(s: BellIndex) -> list[float]:
    """Outcome distribution when the sender returns |0> instead of its half of |g_s>."""
    rho_b = np.eye(2) / 2  # B's half of any Bell state
    rho = np.kron(np.diag([1.0, 0.0]), rho_b)
    return [float(np.real(bell_vector(t).conj() @ rho @ bell_vector(t))) for t in BELL_INDICES]
