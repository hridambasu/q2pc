"""Crepeau's quantum oblivious transfer from bit commitment (Appendix A.8).

The sender P sends 2n BB84 qubits; the receiver Q measures each in a random
basis, commits to its bases and outcomes, and opens a random half chosen by
P, who checks consistency (this forces Q to have actually measured).  On the
n unopened positions P announces its bases; Q splits them into N_0, N_1 of
size n/3, putting only matching-basis positions into N_b, and P sends
``m_c XOR (XOR_{k in N_c} s_k)`` for c = 0, 1.

Qubits are simulated exactly.  By default each BB84 qubit is simulated in
closed form (same basis: the encoded bit; different basis: a uniform bit),
which is exactly the Born rule for a single qubit prepared in one BB84 basis
and measured in the other.  ``use_simulator=True`` runs every qubit through
:class:`~q2pc.quantum.simulator.QuantumSystem` instead (slower; used by the
tests to cross-check the closed form).

The paper notes that a *simulation-based* proof against quantum adversaries
needs extractable and equivocal commitments (BCKM21, GLSV21); this module
implements the protocol flow with a pluggable :class:`CommitmentScheme`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from q2pc.ot.base import ObliviousTransfer
from q2pc.ot.commitments import CommitmentScheme, HashCommitment
from q2pc.quantum.bell import H
from q2pc.quantum.simulator import QuantumSystem


class OTAbort(RuntimeError):
    """The sender detected an inconsistent opening."""


@dataclass
class _BB84:
    """Exact single-qubit BB84 channel."""

    rng: random.Random
    system: QuantumSystem | None = None

    def send_and_measure(self, bit: int, basis: int, meas_basis: int) -> int:
        if self.system is None:
            return bit if basis == meas_basis else self.rng.getrandbits(1)
        (q,) = self.system.alloc(1)
        if bit:
            self.system.apply(np.array([[0, 1], [1, 0]], dtype=complex), [q])
        if basis:
            self.system.apply(H, [q])
        out = self.system.measure([q], H if meas_basis else None)
        self.system.discard([q])
        return out


class CrepeauOT(ObliviousTransfer):
    """Bit OT with ``2n`` BB84 qubits per transfer (``n`` divisible by 3)."""

    def __init__(
        self,
        n: int = 96,
        commitment: CommitmentScheme | None = None,
        rng: random.Random | None = None,
        use_simulator: bool = False,
        max_retries: int = 20,
    ) -> None:
        super().__init__()
        if n % 3 or n < 3:
            raise ValueError("n must be a positive multiple of 3")
        self.n = n
        self.commitment = commitment or HashCommitment()
        self.rng = rng or random.SystemRandom()
        system = QuantumSystem(np.random.default_rng(self.rng.getrandbits(64))) if use_simulator else None
        self.channel = _BB84(self.rng, system)
        self.max_retries = max_retries

    def transfer(self, m0: int, m1: int, choice: int) -> int:
        for _ in range(self.max_retries):
            out = self._attempt(m0 & 1, m1 & 1, choice & 1)
            if out is not None:
                self.stats.transfers += 1
                return out
            self.stats.aborts += 1
        raise OTAbort("receiver could not find enough matching bases")

    def _attempt(self, m0: int, m1: int, b: int) -> int | None:
        n, rng = self.n, self.rng
        # 1-3: P prepares |s_k>_{beta_k} for 2n positions and sends them.
        s = [rng.getrandbits(1) for _ in range(2 * n)]
        beta = [rng.getrandbits(1) for _ in range(2 * n)]
        # 4-5: Q measures in random bases.
        beta_hat = [rng.getrandbits(1) for _ in range(2 * n)]
        r = [self.channel.send_and_measure(s[k], beta[k], beta_hat[k]) for k in range(2 * n)]
        self.stats.qubits += 2 * n
        # 6: Q commits to (beta_hat_k, r_k) for every position.
        coms, openings = [], []
        for k in range(2 * n):
            com, op = self.commitment.commit(bytes([beta_hat[k], r[k]]))
            coms.append(com)
            openings.append(op)
        self.stats.commitments += 2 * n
        # 7: P challenges: for each k in [n], open position n*f_k + k.
        f = [rng.getrandbits(1) for _ in range(n)]
        # 8-9: Q opens; P checks the commitments and the outcomes.
        for k in range(n):
            pos = n * f[k] + k
            op = openings[pos]
            if not self.commitment.verify(coms[pos], op):
                raise OTAbort("commitment opening failed")
            bh, rk = op.value[0], op.value[1]
            if bh == beta[pos] and rk != s[pos]:
                raise OTAbort("inconsistent outcome in a matching basis")
        # 10: keep the unopened position of each pair.
        keep = [k + n if f[k] == 0 else k for k in range(n)]
        sP = [s[p] for p in keep]
        bP = [beta[p] for p in keep]
        rQ = [r[p] for p in keep]
        bQ = [beta_hat[p] for p in keep]
        # 11-12: P announces bases; Q builds N_b (matching) and N_{1-b} (mismatching).
        good = [k for k in range(n) if bP[k] == bQ[k]]
        bad = [k for k in range(n) if bP[k] != bQ[k]]
        size = n // 3
        if len(good) < size or len(bad) < size:
            return None
        rng.shuffle(good)
        rng.shuffle(bad)
        sets = {b: good[:size], 1 - b: bad[:size]}
        if set(sets[0]) & set(sets[1]):  # pragma: no cover - impossible by construction
            raise OTAbort("sets not disjoint")
        # 13: P masks both messages.
        mh = [m ^ _xor(sP[k] for k in sets[c]) for c, m in ((0, m0), (1, m1))]
        # 14: Q unmasks its choice.
        return mh[b] ^ _xor(rQ[k] for k in sets[b])


def _xor(bits) -> int:  # type: ignore[no-untyped-def]
    acc = 0
    for x in bits:
        acc ^= x
    return acc
