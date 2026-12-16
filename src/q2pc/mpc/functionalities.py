"""Share-generation functionalities and their secure-with-abort realizations.

* :class:`ComparisonShareGen` -- F_cGF (Section 3.2, Appendix C.3): for one
  slot, b = f_GT(x, y) on the committed per-round inputs; AMD randomness
  r = r_1 + r_2; output uniform XOR shares sigma_S, sigma_R of
  c = iota(Enc(X_b; r)) to the slot's sender and receiver.

* :class:`XorShareGen` -- ShareGen_XOR (Appendix D): the classical part of
  QEShareGen, computed inside one circuit.  It checks the inputs, samples the
  revelation round r ~ Geom(1/5) bit by bit (a coin of bias exactly 1/5 by
  rejection sampling on three uniform bits, up to ``lam`` tries), the dummy
  inputs, and outputs to every slot's sender/receiver the shares of the
  AMD-encoded message.  The revelation round never leaves the circuit.

Both are evaluated either *ideally* (a trusted party computes them) or with
:func:`~q2pc.mpc.gmw.run_gmw` over an oblivious-transfer backend.  The GMW
realization is secure against semi-honest parties in the OT-hybrid model;
malicious security needs a standard compiler (GMW87, IPS08), which the paper
invokes generically (Appendix C.4, Corollary 2) and which is not implemented
here.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import cached_property
from typing import Literal

from q2pc.crypto.amd import AMDCode, BellIndex, bits_to_indices, indices_to_bits
from q2pc.mpc.circuit import Circuit, Wire
from q2pc.mpc.gadgets import amd_encode_bit, greater_than, int_to_bits, mux
from q2pc.mpc.gmw import run_gmw
from q2pc.ot.base import IdealOT, ObliviousTransfer
from q2pc.protocols.functions import XOR_X, XOR_Y, f_gt, f_xor
from q2pc.quantum.transport import MessageAlphabet

Backend = Literal["ideal", "gmw"]


@dataclass
class SlotShares:
    """sigma_S for the slot's sender and sigma_R for its receiver."""

    sigma_s: list[BellIndex]
    sigma_r: list[BellIndex]


@dataclass
class EvalStats:
    evaluations: int = 0
    and_gates: int = 0
    ots: int = 0


# --------------------------------------------------------------------------
# F_cGF
# --------------------------------------------------------------------------
@dataclass
class ComparisonShareGen:
    """F_cGF for n-bit per-round inputs."""

    n_bits: int
    alphabet: MessageAlphabet
    backend: Backend = "gmw"
    ot: ObliviousTransfer = field(default_factory=IdealOT)
    rng: random.Random = field(default_factory=random.SystemRandom)
    stats: EvalStats = field(default_factory=EvalStats)

    @property
    def code(self) -> AMDCode:
        return self.alphabet.code

    def circuit(self, sender: int) -> Circuit:
        return self._circuits[sender]

    @cached_property
    def _circuits(self) -> dict[int, Circuit]:
        return {s: self._build(s) for s in (1, 2)}

    def _build(self, sender: int) -> Circuit:
        code, k = self.code, self.code.field.kappa
        c = Circuit()
        x = c.input(1, self.n_bits)
        r1 = c.input(1, k)
        rho1 = c.input(1, 2 * code.num_pairs) if sender == 1 else []
        y = c.input(2, self.n_bits)
        r2 = c.input(2, k)
        rho2 = c.input(2, 2 * code.num_pairs) if sender == 2 else []
        b = greater_than(c, x, y)
        r = [c.xor(u, v) for u, v in zip(r1, r2)]
        cw = amd_encode_bit(c, code, self.alphabet.label(0), self.alphabet.label(1), b, r)
        rho = rho1 or rho2
        c.output("sigma_r", [c.xor(u, v) for u, v in zip(cw, rho)], (3 - sender,))
        return c

    def evaluate(self, x: int, y: int, sender: int) -> SlotShares:
        """One call on per-round inputs x (from P1) and y (from P2)."""
        code = self.code
        L2 = 2 * code.num_pairs
        k = code.field.kappa
        self.stats.evaluations += 1
        if self.backend == "ideal":
            r = self.alphabet.random_r(self.rng)
            c = self.alphabet.codeword_indices(f_gt(x, y), r)
            sigma_s = [(self.rng.getrandbits(1), self.rng.getrandbits(1)) for _ in c]
            return SlotShares(sigma_s, [(u ^ a, v ^ b) for (u, v), (a, b) in zip(c, sigma_s)])
        rho = [self.rng.getrandbits(1) for _ in range(L2)]
        in1 = int_to_bits(x, self.n_bits) + [self.rng.getrandbits(1) for _ in range(k)]
        in2 = int_to_bits(y, self.n_bits) + [self.rng.getrandbits(1) for _ in range(k)]
        if sender == 1:
            in1 += rho
        else:
            in2 += rho
        before = self.ot.stats.transfers
        res = run_gmw(self.circuit(sender), in1, in2, self.ot, self.rng, self.rng)
        self.stats.and_gates += res.and_gates
        self.stats.ots += self.ot.stats.transfers - before
        sigma_r = res.outputs[3 - sender]["sigma_r"]
        return SlotShares(bits_to_indices(rho), bits_to_indices(sigma_r))


# --------------------------------------------------------------------------
# ShareGen_XOR
# --------------------------------------------------------------------------
def _coin_one_fifth(c: Circuit, tries: list[list[Wire]]) -> Wire:
    """A coin of bias exactly 1/5: first 3-bit value in {0..4}; coin = [value = 0]."""
    found = c.const(0)
    coin = c.const(0)
    for t0, t1, t2 in tries:
        n1, n0 = c.not_(t1), c.not_(t0)
        low_zero = c.and_(n1, n0)
        accept = c.or_(c.not_(t2), low_zero)  # value <= 4
        is_zero = c.and_(c.not_(t2), low_zero)
        take = c.and_(accept, c.not_(found))
        coin = c.xor(coin, c.and_(take, is_zero))
        found = c.xor(found, take)
    return coin


def _uniform_of_three(c: Circuit, tries: list[list[Wire]]) -> list[Wire]:
    """First 2-bit value in {0, 1, 2} (two wires, LSB first); 0 if none."""
    found = c.const(0)
    out = [c.const(0), c.const(0)]
    for h0, h1 in tries:
        accept = c.not_(c.and_(h0, h1))
        take = c.and_(accept, c.not_(found))
        out = [c.xor(out[0], c.and_(take, h0)), c.xor(out[1], c.and_(take, h1))]
        found = c.xor(found, take)
    return out


def _f_xor_circuit(c: Circuit, x: list[Wire], y: Wire) -> Wire:
    """f(x, y) = [x != y] on valid inputs: x1 XOR (NOT x1 AND (x0 XOR y))."""
    x0, x1 = x
    return c.xor(x1, c.and_(c.not_(x1), c.xor(x0, y)))


@dataclass
class XorShareGen:
    """ShareGen_XOR: the classical part of QEShareGen as one circuit."""

    N: int
    alphabet: MessageAlphabet
    lam: int = 40  # rejection-sampling tries; error <= N (3/8)^lam
    backend: Backend = "gmw"
    ot: ObliviousTransfer = field(default_factory=IdealOT)
    rng: random.Random = field(default_factory=random.SystemRandom)
    stats: EvalStats = field(default_factory=EvalStats)

    @property
    def code(self) -> AMDCode:
        return self.alphabet.code

    @property
    def tape_bits_per_round(self) -> int:
        return 3 * self.lam + 2 * self.lam + 1 + 2 * self.code.field.kappa

    @cached_property
    def circuit(self) -> Circuit:
        code, k, lam = self.code, self.code.field.kappa, self.lam
        L2 = 2 * code.num_pairs
        c = Circuit()
        x = c.input(1, 2)
        tape1 = c.input(1, self.N * self.tape_bits_per_round)
        rho1 = c.input(1, self.N * L2)  # P1 sends the b-slots (2, l)
        y = c.input(2, 1)[0]
        tape2 = c.input(2, self.N * self.tape_bits_per_round)
        rho2 = c.input(2, self.N * L2)  # P2 sends the a-slots (1, l)
        tape = [c.xor(u, v) for u, v in zip(tape1, tape2)]

        valid = c.not_(c.and_(x[0], x[1]))
        c.output("valid", [valid], (1, 2))
        fxy = _f_xor_circuit(c, x, y)
        before = c.const(1)  # l < r so far
        T = self.tape_bits_per_round
        for ell in range(self.N):
            seg = tape[ell * T : (ell + 1) * T]
            coin_bits, seg = seg[: 3 * lam], seg[3 * lam :]
            xh_bits, seg = seg[: 2 * lam], seg[2 * lam :]
            yh, seg = seg[0], seg[1:]
            ra, rb = seg[:k], seg[k : 2 * k]
            coin = _coin_one_fifth(c, [coin_bits[3 * i : 3 * i + 3] for i in range(lam)])
            before = c.and_(before, c.not_(coin))
            xh = _uniform_of_three(c, [xh_bits[2 * i : 2 * i + 2] for i in range(lam)])
            a = mux(c, before, [_f_xor_circuit(c, x, yh)], [fxy])[0]
            b = mux(c, before, [_f_xor_circuit(c, xh, y)], [fxy])[0]
            for slot_w, bit, r, rho in (
                (1, a, ra, rho2[ell * L2 : (ell + 1) * L2]),
                (2, b, rb, rho1[ell * L2 : (ell + 1) * L2]),
            ):
                cw = amd_encode_bit(c, code, self.alphabet.label(0), self.alphabet.label(1), bit, r)
                c.output(f"slot{slot_w},{ell + 1}", [c.xor(u, v) for u, v in zip(cw, rho)], (slot_w,))
        return c

    def evaluate(self, x: int, y: int) -> dict[tuple[int, int], SlotShares] | None:
        """Shares for every slot, or None if an input is invalid (abort)."""
        self.stats.evaluations += 1
        if self.backend == "ideal":
            return self._ideal(x, y)
        L2 = 2 * self.code.num_pairs
        rho1 = [self.rng.getrandbits(1) for _ in range(self.N * L2)]
        rho2 = [self.rng.getrandbits(1) for _ in range(self.N * L2)]
        tape1 = [self.rng.getrandbits(1) for _ in range(self.N * self.tape_bits_per_round)]
        tape2 = [self.rng.getrandbits(1) for _ in range(self.N * self.tape_bits_per_round)]
        x_bits = int_to_bits(x, 2) if 0 <= x < 4 else [1, 1]
        y_bits = [y & 1] if y in (0, 1) else [0]
        before = self.ot.stats.transfers
        res = run_gmw(self.circuit, x_bits + tape1 + rho1, y_bits + tape2 + rho2, self.ot, self.rng, self.rng)
        self.stats.and_gates += res.and_gates
        self.stats.ots += self.ot.stats.transfers - before
        if not res.outputs[1]["valid"][0] or y not in XOR_Y:
            return None
        out: dict[tuple[int, int], SlotShares] = {}
        for ell in range(1, self.N + 1):
            for w, rho in ((1, rho2), (2, rho1)):
                seg = rho[(ell - 1) * L2 : ell * L2]
                out[(w, ell)] = SlotShares(bits_to_indices(seg), bits_to_indices(res.outputs[w][f"slot{w},{ell}"]))
        return out

    def _ideal(self, x: int, y: int) -> dict[tuple[int, int], SlotShares] | None:
        if x not in XOR_X or y not in XOR_Y:
            return None
        rng = self.rng
        r = 1
        while rng.random() >= 0.2 and r <= self.N:
            r += 1
        out = {}
        for ell in range(1, self.N + 1):
            if ell < r:
                msgs = {1: f_xor(x, rng.choice(XOR_Y)), 2: f_xor(rng.choice(XOR_X), y)}
            else:
                msgs = {1: f_xor(x, y), 2: f_xor(x, y)}
            for w in (1, 2):
                c = self.alphabet.codeword_indices(msgs[w], self.alphabet.random_r(rng))
                bits = indices_to_bits(c)
                sig_s = [rng.getrandbits(1) for _ in bits]
                sig_r = [u ^ v for u, v in zip(bits, sig_s)]
                out[(w, ell)] = SlotShares(bits_to_indices(sig_s), bits_to_indices(sig_r))
        return out
