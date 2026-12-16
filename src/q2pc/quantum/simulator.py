"""A small exact density-matrix simulator with lazily merged subsystems.

The protocols handle many EPR pairs, but honest operations never entangle
different pairs.  The simulator therefore keeps the global state as a tensor
product of *groups* of qubits and merges groups only when an operation acts
on qubits from several of them.  Measured qubits are split off again, so the
groups stay small and every operation is exact (no sampling of amplitudes,
no truncation).

Qubits are referred to by integer handles returned by :meth:`QuantumSystem.alloc`.
In every multi-qubit operator the first listed qubit is the most significant
tensor factor.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import count

import numpy as np

Qubit = int

MAX_GROUP_QUBITS = 14


@dataclass
class _Group:
    qubits: list[Qubit]
    rho: np.ndarray  # shape (2^n, 2^n)

    @property
    def n(self) -> int:
        return len(self.qubits)


def _apply_on_axes(tensor: np.ndarray, op: np.ndarray, axes: Sequence[int]) -> np.ndarray:
    """Contract ``op`` (acting on len(axes) qubits) into the given tensor axes."""
    k = len(axes)
    op_t = op.reshape([2] * (2 * k))
    out = np.tensordot(op_t, tensor, axes=(list(range(k, 2 * k)), list(axes)))
    return np.moveaxis(out, list(range(k)), list(axes))


class QuantumSystem:
    """Exact mixed-state simulator for the qubits exchanged by the protocols."""

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        self.rng = rng if rng is not None else np.random.default_rng()
        self._groups: dict[int, _Group] = {}
        self._where: dict[Qubit, int] = {}
        self._qid = count()
        self._gid = count()

    # ------------------------------------------------------------- allocation
    def alloc(self, n: int = 1) -> list[Qubit]:
        """Allocate ``n`` fresh qubits, each in state |0>."""
        out = []
        for _ in range(n):
            q = next(self._qid)
            g = next(self._gid)
            rho = np.zeros((2, 2), dtype=complex)
            rho[0, 0] = 1.0
            self._groups[g] = _Group([q], rho)
            self._where[q] = g
            out.append(q)
        return out

    def alloc_state(self, state: np.ndarray, n: int) -> list[Qubit]:
        """Allocate ``n`` qubits jointly prepared in a pure state or density matrix."""
        state = np.asarray(state, dtype=complex)
        rho = np.outer(state, state.conj()) if state.ndim == 1 else state
        if rho.shape != (2**n, 2**n):
            raise ValueError("state has the wrong dimension")
        qubits = [next(self._qid) for _ in range(n)]
        g = next(self._gid)
        self._groups[g] = _Group(list(qubits), rho.copy())
        for q in qubits:
            self._where[q] = g
        return qubits

    @property
    def live_qubits(self) -> int:
        return len(self._where)

    def _check(self, qubits: Sequence[Qubit]) -> None:
        if len(set(qubits)) != len(qubits):
            raise ValueError("repeated qubit in operation")
        for q in qubits:
            if q not in self._where:
                raise KeyError(f"qubit {q} does not exist (discarded?)")

    # ---------------------------------------------------------------- merging
    def _merge(self, qubits: Sequence[Qubit]) -> _Group:
        gids = []
        for q in qubits:
            g = self._where[q]
            if g not in gids:
                gids.append(g)
        if len(gids) == 1:
            return self._groups[gids[0]]
        total = sum(self._groups[g].n for g in gids)
        if total > MAX_GROUP_QUBITS:
            raise MemoryError(f"operation would entangle {total} qubits (limit {MAX_GROUP_QUBITS})")
        new_qubits: list[Qubit] = []
        rho = np.ones((1, 1), dtype=complex)
        for g in gids:
            grp = self._groups.pop(g)
            new_qubits.extend(grp.qubits)
            rho = np.kron(rho, grp.rho)
        gid = next(self._gid)
        grp = _Group(new_qubits, rho)
        self._groups[gid] = grp
        for q in new_qubits:
            self._where[q] = gid
        return grp

    # ------------------------------------------------------------- operations
    def apply_kraus(self, kraus: Sequence[np.ndarray], qubits: Sequence[Qubit]) -> None:
        """Apply the channel rho -> sum_K K rho K^dagger to ``qubits``.

        Kraus operators may map k qubits to k qubits only; ancillas are
        allocated separately and passed among ``qubits``.
        """
        self._check(qubits)
        grp = self._merge(qubits)
        n = grp.n
        pos = [grp.qubits.index(q) for q in qubits]
        t = grp.rho.reshape([2] * (2 * n))
        acc = np.zeros_like(t)
        for K in kraus:
            K = np.asarray(K, dtype=complex)
            if K.shape != (2 ** len(qubits),) * 2:
                raise ValueError("Kraus operator has the wrong shape")
            left = _apply_on_axes(t, K, pos)
            acc = acc + _apply_on_axes(left, K.conj(), [n + p for p in pos])
        grp.rho = acc.reshape(2**n, 2**n)

    def apply(self, unitary: np.ndarray, qubits: Sequence[Qubit]) -> None:
        self.apply_kraus([unitary], qubits)

    def measure(self, qubits: Sequence[Qubit], basis: np.ndarray | None = None) -> int:
        """Projectively measure ``qubits``.

        ``basis`` is a unitary whose *columns* are the measurement basis
        vectors; the default is the computational basis.  The outcome index is
        returned, and the measured qubits are left in the corresponding basis
        state, split off into their own group.
        """
        self._check(qubits)
        k = len(qubits)
        if basis is not None:
            self.apply(np.asarray(basis, dtype=complex).conj().T, qubits)
        grp = self._merge(qubits)
        n = grp.n
        pos = [grp.qubits.index(q) for q in qubits]
        rest = [i for i in range(n) if i not in pos]
        t = grp.rho.reshape([2] * (2 * n))
        perm = pos + rest
        t = t.transpose(perm + [n + p for p in perm])
        dm, dr = 2**k, 2 ** (n - k)
        mat = t.reshape(dm, dr, dm, dr)
        probs = np.real(np.einsum("ajaj->a", mat))
        probs = np.clip(probs, 0.0, None)
        probs = probs / probs.sum()
        outcome = int(self.rng.choice(dm, p=probs))
        rest_rho = mat[outcome, :, outcome, :] / probs[outcome]

        # Split: the measured qubits become a fresh group in the basis state.
        del self._groups[self._where[qubits[0]]]
        rest_qubits = [grp.qubits[i] for i in rest]
        if rest_qubits:
            g = next(self._gid)
            self._groups[g] = _Group(rest_qubits, rest_rho)
            for q in rest_qubits:
                self._where[q] = g
        meas = np.zeros((dm, dm), dtype=complex)
        meas[outcome, outcome] = 1.0
        g = next(self._gid)
        self._groups[g] = _Group(list(qubits), meas)
        for q in qubits:
            self._where[q] = g
        if basis is not None:
            self.apply(np.asarray(basis, dtype=complex), qubits)
        return outcome

    def outcome_distribution(self, qubits: Sequence[Qubit], basis: np.ndarray | None = None) -> np.ndarray:
        """Exact outcome distribution of :meth:`measure`, without measuring."""
        rho = self.reduced(qubits)
        if basis is not None:
            B = np.asarray(basis, dtype=complex)
            rho = B.conj().T @ rho @ B
        return np.clip(np.real(np.diag(rho)), 0.0, None)

    def reduced(self, qubits: Sequence[Qubit]) -> np.ndarray:
        """Reduced density matrix of ``qubits`` (in the listed order)."""
        self._check(qubits)
        gids: list[int] = []
        for q in qubits:
            if self._where[q] not in gids:
                gids.append(self._where[q])
        # Reduce each group separately, then take the tensor product.
        parts: list[tuple[list[Qubit], np.ndarray]] = []
        for g in gids:
            grp = self._groups[g]
            keep = [q for q in qubits if self._where[q] == g]
            parts.append((keep, _partial(grp, keep)))
        order: list[Qubit] = []
        rho = np.ones((1, 1), dtype=complex)
        for keep, r in parts:
            order.extend(keep)
            rho = np.kron(rho, r)
        n = len(order)
        perm = [order.index(q) for q in qubits]
        t = rho.reshape([2] * (2 * n)).transpose(perm + [n + p for p in perm])
        return t.reshape(2**n, 2**n)

    def discard(self, qubits: Sequence[Qubit]) -> None:
        """Trace out ``qubits``."""
        self._check(qubits)
        for q in qubits:
            g = self._where.pop(q)
            grp = self._groups[g]
            keep = [x for x in grp.qubits if x != q]
            if keep:
                grp.rho = _partial(grp, keep)
                grp.qubits = keep
            else:
                del self._groups[g]


def _partial(grp: _Group, keep: Sequence[Qubit]) -> np.ndarray:
    n = grp.n
    pos = [grp.qubits.index(q) for q in keep]
    drop = [i for i in range(n) if i not in pos]
    t = grp.rho.reshape([2] * (2 * n))
    perm = pos + drop
    t = t.transpose(perm + [n + p for p in perm])
    dk, dd = 2 ** len(pos), 2 ** len(drop)
    return np.einsum("ajbj->ab", t.reshape(dk, dd, dk, dd))
