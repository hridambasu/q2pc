"""Real-world protocols without a trusted dealer.

* :class:`RealMillionaires` -- the protocol pi^rho of Section 3.2
  (Algorithms 3 and 4).  The dealer's duties are carried out by
  G = (F_com, F_cGF, F_ZK):

  - F_com: each party commits bitwise to its per-round inputs with the
    hash-based polynomial commitment (:func:`~q2pc.zk.qzkp.commit_round_inputs`);
  - F_cGF: one secure evaluation per slot of the comparison on the per-round
    inputs, producing XOR shares of the AMD codeword
    (:class:`~q2pc.mpc.functionalities.ComparisonShareGen`, GMW over OT);
  - F_ZK: each party proves R_cons about its commitments with Pi_QZKP
    (:mod:`q2pc.zk.qzkp`).

  Output shares travel by superdense coding.

* :class:`RealEmbeddedXor` -- pi_XOR of Appendix D: one call to
  ShareGen_XOR (:class:`~q2pc.mpc.functionalities.XorShareGen`), then the
  superdense transport and the reconstruction of Algorithm 6.

Scope (as in the paper): the GMW evaluation here is secure against
semi-honest parties; Corollary 2 obtains malicious security with a generic
compiler.  Linking the GF inputs to the commitments (commit-and-prove,
Appendix E.7) is a requirement on the instantiation that the paper states
and does not prove; here honest parties feed GF exactly their committed
values, and so do the provided adversaries.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np

from q2pc.crypto.amd import AMDCode
from q2pc.crypto.gf2k import GF2k
from q2pc.mpc.functionalities import Backend, ComparisonShareGen, SlotShares, XorShareGen
from q2pc.ot.base import IdealOT, ObliviousTransfer
from q2pc.protocols.adversary import Adversary, Slot
from q2pc.protocols.functions import XOR_X, XOR_Y, f_gt, f_xor
from q2pc.protocols.locked import RunResult, _finish, slots
from q2pc.quantum.simulator import QuantumSystem
from q2pc.quantum.transport import (
    REJECT,
    MessageAlphabet,
    SuperdenseSlot,
    superdense_prepare,
    superdense_receive,
    superdense_release,
)
from q2pc.zk import qzkp
from q2pc.zk.qzkp import Domain, ZKParams

_SYSRAND = random.SystemRandom()


@dataclass
class RealParams:
    kappa: int = 16
    d: int = 1
    backend: Backend = "gmw"
    zk: ZKParams = field(default_factory=ZKParams)

    def alphabet(self) -> MessageAlphabet:
        return MessageAlphabet.standard(AMDCode(GF2k(self.kappa), self.d), [0, 1])


# --------------------------------------------------------------------------
# Adversary hooks specific to the real world
# --------------------------------------------------------------------------
@dataclass
class RoundInputs:
    """A party's per-round inputs (Algorithm 3) and the witness it will use."""

    own: list[int]  # u_k: inputs to its own output function
    other: list[int]  # v_k: inputs to the other party's output function
    target: int  # claimed real round k* (1-based)
    garbage_side: list[int] = field(default_factory=list)  # 0: below z_1, 1: above z_N


def honest_round_inputs(domain: Domain, party: int, index: int, rng: random.Random) -> RoundInputs:
    """Algorithm 3, lines 2-3."""
    z = domain.values[index - 1]
    sides = [rng.getrandbits(1) for _ in range(domain.N)]
    own = [z if k == index - 1 else (domain.above() if sides[k] else domain.below()) for k in range(domain.N)]
    return RoundInputs(own, [z] * domain.N, index, sides)


class RealAdversary(Adversary):
    """Adversary with control over the per-round inputs and its proof."""

    def round_inputs(self, domain: Domain, honest: RoundInputs) -> RoundInputs:
        return honest

    def abort_zk(self) -> bool:
        return False


class EarlyPlacementAdversary(RealAdversary):
    """Puts its real input into round 1 of its own function (violates C6).

    Without (C6) this would let it learn the output in round 1 (proof of
    Theorem 5); with Pi_QZKP the proof is rejected and the honest party
    outputs def(1).
    """

    def round_inputs(self, domain: Domain, honest: RoundInputs) -> RoundInputs:
        own = list(honest.own)
        z = honest.other[0]
        own[honest.target - 1] = domain.below()
        own[0] = z
        return RoundInputs(own, honest.other, 1, honest.garbage_side)


class BinarySearchAdversary(RealAdversary):
    """Uses in-range values in several rounds of its own function (violates C1/C2)."""

    def round_inputs(self, domain: Domain, honest: RoundInputs) -> RoundInputs:
        own = list(domain.values)  # every round "real"
        return RoundInputs(own, honest.other, honest.target, honest.garbage_side)


# --------------------------------------------------------------------------
# pi^rho for the millionaires' problem
# --------------------------------------------------------------------------
class RealMillionaires:
    """Algorithms 3 and 4 with G realized by commitments, GMW and Pi_QZKP."""

    def __init__(self, N: int, params: RealParams | None = None, ot: ObliviousTransfer | None = None) -> None:
        self.N = N
        self.params = params or RealParams()
        self.domain = Domain.standard(N)
        self.alphabet = self.params.alphabet()
        self.ot = ot or IdealOT()

    def _default(self, w: int, k: int, own_index: int, out: Any) -> Any:
        if w == 1:
            return out if k > own_index else f_gt(own_index, max(k - 1, 1))
        return out if k > own_index else 0

    def run(
        self,
        i: int,
        j: int,
        adversary: RealAdversary | None = None,
        corrupted: int | None = None,
        rng: random.Random | None = None,
    ) -> RunResult:
        rng = rng or _SYSRAND
        if (adversary is None) != (corrupted is None):
            raise ValueError("give both adversary and corrupted, or neither")
        dom, prm = self.domain, self.params
        system = QuantumSystem(np.random.default_rng(rng.getrandbits(64)))
        if adversary is not None:
            adversary.party = corrupted
            adversary.system = system
            adversary.alphabet = self.alphabet
        index = {1: i, 2: j}
        for w in (1, 2):
            if w != corrupted and not 1 <= index[w] <= self.N:
                raise ValueError("honest input out of range")
        honest = [w for w in (1, 2) if w != corrupted]
        out: dict[int, Any] = {w: None for w in (1, 2)}
        stats: dict[str, Any] = {}

        def abort_all(slot_k: int, **kw: Any) -> RunResult:
            outs = {w: self._default(w, slot_k, index[w], out[w]) for w in honest}
            return _finish(outs, adversary, corrupted, meta=stats, **kw)

        # ---------------- Algorithm 3: share generation -------------------
        ri: dict[int, RoundInputs] = {}
        for w in (1, 2):
            h = honest_round_inputs(dom, w, index[w] if 1 <= index[w] <= self.N else 1, rng)
            ri[w] = adversary.round_inputs(dom, h) if w == corrupted and adversary else h
        committed = {w: qzkp.commit_round_inputs(dom, ri[w].own, ri[w].other, prm.zk, rng) for w in (1, 2)}
        if adversary is not None and adversary.abort_share_generation():
            return abort_all(1, dealer_aborted=True)
        gf = ComparisonShareGen(dom.ell, self.alphabet, prm.backend, self.ot, rng)
        shares: dict[Slot, SlotShares] = {}
        qslots: dict[Slot, SuperdenseSlot] = {}
        for k in range(1, self.N + 1):
            for w in (1, 2):
                # Slot (w, k): output function of P_w; P1 supplies x_w^(k), P2 supplies y_w^(k).
                x = ri[1].own[k - 1] if w == 1 else ri[1].other[k - 1]
                y = ri[2].other[k - 1] if w == 1 else ri[2].own[k - 1]
                sh = gf.evaluate(x, y, sender=3 - w)
                shares[(w, k)] = sh
                qslots[(w, k)] = superdense_prepare(system, sh.sigma_r)  # P_w keeps B, sends A
                if adversary is not None and 3 - w == corrupted:
                    adversary.holdings[(w, k)] = qslots[(w, k)].a_halves
        stats.update(gf_evaluations=gf.stats.evaluations, and_gates=gf.stats.and_gates, ots=gf.stats.ots)

        # ---------------- Algorithm 4, phase 1: input consistency --------
        for a in (1, 2):
            if a == corrupted and adversary is not None and adversary.abort_zk():
                return abort_all(1, halted=("zk", a))
            if a != corrupted:
                wit = qzkp.derive_witness(dom, ri[a].own, ri[a].other, ri[a].target)
            else:
                wit = _adv_witness(dom, ri[a])
            proof = qzkp.prove(dom, committed[a], wit, prm.zk, rng, label=b"P%d" % a, strict=(a != corrupted))
            stats[f"zk_proof_P{a}_field_elements"] = proof.size_field_elements()
            if not qzkp.verify(dom, committed[a].commitment, proof, prm.zk, label=b"P%d" % a):
                return abort_all(1, halted=("zk", a), forgery=True)

        # ---------------- Algorithm 4, phase 2: reconstruction -----------
        for k in range(1, self.N + 1):
            for slot in ((1, k), (2, k)):
                w_recv, _ = slot
                sender = 3 - w_recv
                q = qslots[slot]
                if sender == corrupted:
                    assert adversary is not None
                    superdense_release(system, q.a_halves, shares[slot].sigma_s)
                    returned = adversary.release(slot, q.a_halves)
                else:
                    returned = superdense_release(system, q.a_halves, shares[slot].sigma_s)
                if w_recv == corrupted:
                    assert adversary is not None
                    adversary.on_registers(
                        slot, returned, partial(superdense_receive, system, self.alphabet, q, returned)
                    )
                    continue
                if returned is None:
                    return abort_all(k, halted=slot)
                v = superdense_receive(system, self.alphabet, q, returned)
                if v is REJECT:
                    return abort_all(k, halted=slot, forgery=True)
                if k == index[w_recv]:
                    out[w_recv] = v
                else:
                    side = ri[w_recv].garbage_side[k - 1]
                    expected = side if w_recv == 1 else 1 - side  # [s_k > z_N] / [s'_k < z_1]
                    if v != expected:
                        return abort_all(k, halted=slot, forgery=True)
        outs = {w: out[w] for w in honest}
        return _finish(outs, adversary, corrupted, meta=stats)


def _adv_witness(dom: Domain, r: RoundInputs) -> qzkp.Witness:
    """Best-effort witness for a corrupted party's (possibly invalid) inputs."""
    u = list(r.own) + [0] * (dom.size - dom.N)
    e = [0] * dom.size
    e[r.target - 1] = 1
    sigma = [int(x > dom.zN) for x in u]
    g = [0 if k == r.target - 1 else u[k] for k in range(dom.size)]
    sigma[r.target - 1] = 0
    return qzkp.Witness(e, sigma, g)


# --------------------------------------------------------------------------
# pi_XOR (Appendix D)
# --------------------------------------------------------------------------
class RealEmbeddedXor:
    """ShareGen_XOR + superdense transport + Algorithm 6 reconstruction."""

    def __init__(
        self,
        N: int,
        params: RealParams | None = None,
        ot: ObliviousTransfer | None = None,
        lam: int = 40,
    ) -> None:
        self.N = N
        self.params = params or RealParams()
        self.alphabet = self.params.alphabet()
        self.ot = ot or IdealOT()
        self.lam = lam

    def run(
        self,
        x: int,
        y: int,
        adversary: Adversary | None = None,
        corrupted: int | None = None,
        rng: random.Random | None = None,
    ) -> RunResult:
        rng = rng or _SYSRAND
        if (adversary is None) != (corrupted is None):
            raise ValueError("give both adversary and corrupted, or neither")
        system = QuantumSystem(np.random.default_rng(rng.getrandbits(64)))
        inputs = {1: x, 2: y}
        if adversary is not None:
            adversary.party = corrupted
            adversary.system = system
            adversary.alphabet = self.alphabet
            assert corrupted is not None
            inputs[corrupted] = adversary.submit(inputs[corrupted])
        honest = [w for w in (1, 2) if w != corrupted]
        # Round-0 values, chosen by the parties themselves.
        last = {
            1: f_xor(x, rng.choice(XOR_Y)) if 1 in honest else None,
            2: f_xor(rng.choice(XOR_X), y) if 2 in honest else None,
        }
        stats: dict[str, Any] = {}

        def halt(w: int, **kw: Any) -> RunResult:
            return _finish({w: last[w]}, adversary, corrupted, meta=stats, **kw)

        sg = XorShareGen(self.N, self.alphabet, self.lam, self.params.backend, self.ot, rng)
        xin = inputs[1] if isinstance(inputs[1], int) else -1
        yin = inputs[2] if isinstance(inputs[2], int) else -1
        dealt = None
        if adversary is None or not adversary.abort_share_generation():
            dealt = sg.evaluate(xin, yin)
        stats.update(and_gates=sg.stats.and_gates, ots=sg.stats.ots)
        if dealt is None:
            return _finish({w: last[w] for w in honest}, adversary, corrupted, dealer_aborted=True, meta=stats)

        qslots = {}
        for slot in slots(self.N):
            qslots[slot] = superdense_prepare(system, dealt[slot].sigma_r)
            if adversary is not None and 3 - slot[0] == corrupted:
                adversary.holdings[slot] = qslots[slot].a_halves

        for slot in slots(self.N):
            w_recv, _ = slot
            sender = 3 - w_recv
            q = qslots[slot]
            superdense_release(system, q.a_halves, dealt[slot].sigma_s)
            returned = adversary.release(slot, q.a_halves) if sender == corrupted and adversary else q.a_halves
            if w_recv == corrupted:
                assert adversary is not None
                adversary.on_registers(slot, returned, partial(superdense_receive, system, self.alphabet, q, returned))
                continue
            if returned is None:
                return halt(w_recv, halted=slot)
            v = superdense_receive(system, self.alphabet, q, returned)
            if v is REJECT or v not in (0, 1):
                return halt(w_recv, halted=slot, forgery=True)
            last[w_recv] = v
        return _finish({w: last[w] for w in honest}, adversary, corrupted, meta=stats)
