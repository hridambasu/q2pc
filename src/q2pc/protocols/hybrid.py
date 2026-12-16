"""Hybrid-model quantum protocols: the Bell-AMD transport of a locked protocol.

* :func:`millionaires_hybrid` -- Pi^QMP_Fair (Algorithms 1 and 2).
* :func:`embedded_xor_hybrid` -- Pi^QEP_Fair (Algorithms 5 and 6).

Both are instances of :class:`BellAMDTransport`: a trusted dealer runs
QShareGen, which computes the locked protocol's messages and distributes, for
every slot, the halves of a Bell-AMD encoding (A to the sender, B to the
receiver).  In the reconstruction phase the sender of each slot releases its
A-halves; the receiver Bell-measures and verifies.  A missing share, a
rejected share, or a value the protocol does not allow in that slot makes
the receiver output its default value and halt.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from q2pc.crypto.amd import AMDCode
from q2pc.crypto.gf2k import GF2k
from q2pc.protocols.adversary import Adversary
from q2pc.protocols.locked import (
    LockedGT,
    LockedProtocol,
    LockedXor,
    RunResult,
    _finish,
    slots,
)
from q2pc.quantum.simulator import QuantumSystem
from q2pc.quantum.transport import REJECT, BellAMDShare, MessageAlphabet, gen, verify

_SYSRAND = random.SystemRandom()


@dataclass
class TransportParams:
    """Public parameters F = GF(2^kappa) and odd d of the AMD code."""

    kappa: int = 16
    d: int = 1

    def code(self) -> AMDCode:
        return AMDCode(GF2k(self.kappa), self.d)


class BellAMDTransport:
    """Pi^Q: the Bell-AMD transport of a locked-message protocol (Lemma 5)."""

    def __init__(self, proto: LockedProtocol, params: TransportParams | None = None) -> None:
        self.proto = proto
        self.params = params or TransportParams()
        self.code = self.params.code()
        self.alphabet = MessageAlphabet.standard(self.code, list(proto.alphabet))

    @property
    def forgery_bound(self) -> float:
        """N (d + 1) / q: Theorems 1, 2 and 7."""
        return self.proto.N * self.code.forgery_bound

    # ---------------------------------------------------------------- dealer
    def share_gen(
        self, x: Any, y: Any, system: QuantumSystem, rng: random.Random
    ) -> tuple[dict[tuple[int, int], BellAMDShare], dict[str, Any]] | None:
        """QShareGen / QEShareGen: validate, compute messages, run Gen per slot."""
        if not (self.proto.valid_input(1, x) and self.proto.valid_input(2, y)):
            return None
        msgs, coins = self.proto.dealer(x, y, rng)
        shares = {slot: gen(system, self.alphabet, msgs[slot], rng=rng) for slot in slots(self.proto.N)}
        return shares, {"messages": msgs, **coins}

    # ---------------------------------------------------------------- runner
    def run(
        self,
        x: Any,
        y: Any,
        adversary: Adversary | None = None,
        corrupted: int | None = None,
        rng: random.Random | None = None,
        system: QuantumSystem | None = None,
    ) -> RunResult:
        rng = rng or _SYSRAND
        system = system or QuantumSystem(np.random.default_rng(rng.getrandbits(64)))
        proto = self.proto
        if (adversary is None) != (corrupted is None):
            raise ValueError("give both adversary and corrupted, or neither")

        inputs = {1: x, 2: y}
        honest = {w: proto.init_state(w, inputs[w], rng) for w in (1, 2) if w != corrupted}
        submitted = dict(inputs)
        if adversary is not None:
            adversary.party = corrupted
            adversary.system = system
            adversary.alphabet = self.alphabet
            assert corrupted is not None
            submitted[corrupted] = adversary.submit(inputs[corrupted])

        dealt = None
        if adversary is None or not adversary.abort_share_generation():
            dealt = self.share_gen(submitted[1], submitted[2], system, rng)
        if dealt is None:
            outs = {w: proto.dealer_abort_output(st) for w, st in honest.items()}
            return _finish(outs, adversary, corrupted, dealer_aborted=True)
        shares, meta = dealt
        msgs = meta["messages"]
        if adversary is not None:
            for (w_recv, ell), sh in shares.items():
                if 3 - w_recv == corrupted:
                    adversary.holdings[(w_recv, ell)] = sh.sender_halves

        accepted_wrong = False
        for slot in slots(proto.N):
            w_recv, ell = slot
            sh = shares[slot]
            sender = 3 - w_recv
            if sender == corrupted:
                assert adversary is not None
                returned = adversary.release(slot, sh.sender_halves)
            else:
                returned = sh.sender_halves

            if w_recv == corrupted:
                assert adversary is not None
                adversary.on_registers(
                    slot, returned, partial(verify, system, self.alphabet, returned, sh.receiver_halves)
                )
                continue

            st = honest[w_recv]
            if returned is None:
                outs = {w_recv: proto.default(st, ell)}
                return _finish(outs, adversary, corrupted, halted=slot, meta=meta)
            v = verify(system, self.alphabet, returned, sh.receiver_halves)
            if v is REJECT or not proto.allowed(st, ell, v):
                outs = {w_recv: proto.default(st, ell)}
                return _finish(outs, adversary, corrupted, halted=slot, forgery=True, meta=meta)
            if v != msgs[slot]:
                accepted_wrong = True
            proto.record(st, ell, v)

        outs = {w: proto.final_output(st) for w, st in honest.items()}
        meta["accepted_wrong"] = accepted_wrong
        return _finish(outs, adversary, corrupted, meta=meta)


def millionaires_hybrid(N: int, kappa: int = 16, d: int = 1) -> BellAMDTransport:
    """Pi^QMP_Fair: the millionaires' protocol in the QShareGen-hybrid model."""
    return BellAMDTransport(LockedGT(N), TransportParams(kappa, d))


def embedded_xor_hybrid(N: int, kappa: int = 16, d: int = 1, gamma: float = 0.2) -> BellAMDTransport:
    """Pi^QEP_Fair: the embedded-XOR protocol in the QEShareGen-hybrid model."""
    return BellAMDTransport(LockedXor(N, gamma), TransportParams(kappa, d))
