"""Straight-line black-box simulators in the ideal model with complete fairness.

The ideal model (Appendix A.4): the honest party sends its input to a trusted
party T; the simulator S, which controls the corrupted party, sends one input
(or nothing, in which case T uses a fixed default); T sends f(x', y) (resp.
f(x, y')) to *both* parties.

Each simulator below runs the adversary B once, straight-line, feeding it
exactly the messages it would see in the locked-message protocol, and decides
online when and with what to query T.  The simulator never sees the honest
party's input: it is held by :class:`TrustedParty` only (Remark 2).

* :func:`simulate_gt` -- Proposition 2 (Pi^lock_GT).
* :func:`simulate_xor` -- Theorem 8 / Appendix B.5 (Pi^lock_XOR).
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from q2pc.analysis.ghkl import solve_withhold_distributions
from q2pc.protocols.adversary import Adversary
from q2pc.protocols.functions import XOR_X, XOR_Y, f_xor
from q2pc.protocols.locked import LockedGT, LockedXor, sample_geometric, slots
from q2pc.quantum.transport import BOT


@dataclass
class TrustedParty:
    """T in the ideal model with complete fairness.  Holds the honest input."""

    f: Callable[[Any, Any], Any]
    honest_input: Any
    corrupted: int
    queries: list[Any] = field(default_factory=list)

    def query(self, value: Any) -> Any:
        if self.queries:
            raise RuntimeError("the simulator may query T only once")
        self.queries.append(value)
        if self.corrupted == 1:
            return self.f(value, self.honest_input)
        return self.f(self.honest_input, value)

    @property
    def honest_output(self) -> Any:
        if not self.queries:
            raise RuntimeError("T was never queried")
        v = self.queries[0]
        return self.f(v, self.honest_input) if self.corrupted == 1 else self.f(self.honest_input, v)


@dataclass
class IdealResult:
    honest_output: Any
    adversary_output: Any
    query: Any


# --------------------------------------------------------------------------
# Proposition 2
# --------------------------------------------------------------------------
def simulate_gt(
    proto: LockedGT,
    corrupted: int,
    adversary: Adversary,
    adversary_input: Any,
    T: TrustedParty,
) -> IdealResult:
    """The simulator of Proposition 2.

    Corrupted P1 with input x_{i'} that first withholds in round a: the query
    is x_{min(a, i')}.  Corrupted P2 with input y_{j'} that first withholds in
    round a: the query is y_{j'} if j' < a, else y_{max(a-1, 1)}.
    """
    N = proto.N
    adversary.party = corrupted
    sub = adversary.submit(adversary_input)
    if adversary.abort_share_generation() or not proto.valid_input(corrupted, sub):
        T.query(1)  # x_1 (resp. y_1): the honest party's default output
        return IdealResult(T.honest_output, adversary.output(), 1)

    answer: Any = None
    for w_recv, ell in slots(N):
        if w_recv == corrupted:
            # B receives in this slot.
            if ell == sub:
                answer = T.query(sub)
                adversary.observe((w_recv, ell), answer)
            else:
                adversary.observe((w_recv, ell), BOT)
        else:
            # B sends in this slot.
            if adversary.withhold((w_recv, ell)):
                if not T.queries:
                    if corrupted == 1:
                        T.query(min(ell, sub))
                    else:
                        T.query(max(ell - 1, 1))
                return IdealResult(T.honest_output, adversary.output(), T.queries[0])
    return IdealResult(T.honest_output, adversary.output(), T.queries[0])


# --------------------------------------------------------------------------
# Theorem 8 (Appendix B.5)
# --------------------------------------------------------------------------
def simulate_xor(
    proto: LockedXor,
    corrupted: int,
    adversary: Adversary,
    adversary_input: Any,
    T: TrustedParty,
    rng: random.Random,
) -> IdealResult:
    """The GHKL simulators for f_XOR, using the solved distributions X_{x,a}."""
    gamma = Fraction(proto.gamma).limit_denominator(10**6)
    dists = solve_withhold_distributions(gamma)
    if dists is None:
        raise ValueError(f"no simulator exists for gamma = {proto.gamma} > 1/5")
    adversary.party = corrupted
    sub = adversary.submit(adversary_input)
    if adversary.abort_share_generation() or not proto.valid_input(corrupted, sub):
        q = rng.choice(XOR_X if corrupted == 1 else XOR_Y)
        T.query(q)
        return IdealResult(T.honest_output, adversary.output(), q)

    r = sample_geometric(proto.gamma, rng)
    last: Any = None
    for w_recv, ell in slots(proto.N):
        if w_recv == corrupted:
            if ell < r:
                if corrupted == 1:
                    msg = f_xor(sub, rng.choice(XOR_Y))
                else:
                    msg = f_xor(rng.choice(XOR_X), sub)
            else:
                if not T.queries:
                    T.query(sub)
                msg = T.honest_output
            last = msg
            adversary.observe((w_recv, ell), msg)
        else:
            if adversary.withhold((w_recv, ell)):
                if not T.queries:
                    if corrupted == 1:
                        # Withholding after receiving a_l, l < r.
                        d = dists[(sub, last)]
                        q = _sample(d, rng)
                    else:
                        # Withholding slot (1, l) with l <= r: P1 outputs a dummy.
                        q = rng.choice(XOR_Y)
                    T.query(q)
                return IdealResult(T.honest_output, adversary.output(), T.queries[0])
    if not T.queries:
        T.query(sub)  # r > N: negligible-probability event
    return IdealResult(T.honest_output, adversary.output(), T.queries[0])


def _sample(dist: dict[int, Fraction], rng: random.Random) -> int:
    u = Fraction(rng.random()).limit_denominator(10**12)
    acc = Fraction(0)
    for v, p in dist.items():
        acc += p
        if u < acc:
            return v
    return max(dist)
