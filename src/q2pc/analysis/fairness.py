"""Exact verification of complete fairness for the locked-message protocols.

* :func:`gt_strategies` enumerates every deterministic adaptive adversary
  against Pi^lock_GT (the only information it ever receives is a single bit,
  so the strategy space is finite), and :func:`check_gt_fairness` compares
  the real execution with the Proposition 2 simulator for every pair of
  inputs.  Proposition 2 says the error is 0: honest outputs *and* the
  adversary's views must coincide exactly.

* :func:`xor_real_distribution` / :func:`xor_ideal_distribution` compute,
  with exact rational arithmetic, the joint distribution of the adversary's
  view and the honest output for Pi^lock_XOR and for the GHKL simulator,
  for any deterministic adaptive strategy.  Theorem 8 says their statistical
  distance is at most Pr[r > N] = (1 - gamma)^N.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from q2pc.analysis.ghkl import solve_withhold_distributions
from q2pc.analysis.simulators import TrustedParty, simulate_gt
from q2pc.protocols.adversary import Slot, StrategyAdversary, View
from q2pc.protocols.functions import XOR_X, XOR_Y, f_gt, f_xor
from q2pc.protocols.locked import LockedGT, LockedXor, run_locked

INF = 10**9


# --------------------------------------------------------------------------
# Millionaires: exhaustive check of Proposition 2
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class GTStrategy:
    """A deterministic adversary against Pi^lock_GT.

    ``input`` is the submitted index (``None``: make the dealer abort).  The
    adversary withholds from round ``before`` on if it has not yet received
    its output bit, and from round ``after[b]`` on once it has received b.
    """

    input: int | None
    before: int
    after: tuple[int, int]

    def decide(self, slot: Slot, view: View) -> bool:
        bit = next((m for _, m in view if m in (0, 1)), None)
        threshold = self.before if bit is None else self.after[bit]
        return slot[1] >= threshold

    def adversary(self) -> StrategyAdversary:
        return StrategyAdversary(
            input_choice=(lambda _x: self.input) if self.input is not None else (lambda _x: 0),
            decide=self.decide,
            abort_dealer=self.input is None,
        )


def gt_strategies(N: int) -> Iterator[GTStrategy]:
    rounds = list(range(1, N + 1)) + [INF]
    yield GTStrategy(None, INF, (INF, INF))
    for inp in range(1, N + 1):
        for before, a0, a1 in itertools.product(rounds, rounds, rounds):
            yield GTStrategy(inp, before, (a0, a1))


@dataclass
class GTCheck:
    cases: int
    mismatches: list[tuple[Any, ...]]

    @property
    def ok(self) -> bool:
        return not self.mismatches


def check_gt_fairness(N: int) -> GTCheck:
    """Compare real and ideal executions for every input pair and strategy."""
    proto = LockedGT(N)
    cases = 0
    bad: list[tuple[Any, ...]] = []
    for corrupted in (1, 2):
        for strat in gt_strategies(N):
            for honest_input in range(1, N + 1):
                own = 1  # the corrupted party's real input is irrelevant; it submits strat.input
                x, y = (own, honest_input) if corrupted == 1 else (honest_input, own)
                real = run_locked(proto, x, y, strat.adversary(), corrupted)
                T = TrustedParty(f_gt, honest_input, corrupted)
                ideal = simulate_gt(proto, corrupted, strat.adversary(), own, T)
                cases += 1
                real_honest = real.honest_output(corrupted)
                if real_honest != ideal.honest_output or real.adversary_output != ideal.adversary_output:
                    bad.append((corrupted, strat, honest_input, real_honest, ideal.honest_output))
    return GTCheck(cases, bad)


def naive_default_counterexample(N: int) -> tuple[int, list[int]]:
    """Remark 1: "P1 outputs 1 whenever P2 aborts in a round l <= i" is not simulatable.

    Take i = 1 and a corrupted P2 that aborts before releasing anything.  The
    naive rule makes P1 output 1, but f_GT(x_1, y') = 0 for every y'.
    Returns P1's naive output and the set of outputs the ideal world allows.
    """
    naive_output = 1
    achievable = sorted({f_gt(1, yp) for yp in range(1, N + 1)})
    return naive_output, achievable


# --------------------------------------------------------------------------
# Embedded XOR: exact distributions for Theorem 8
# --------------------------------------------------------------------------
Decide = Callable[[Slot, tuple[tuple[Slot, int], ...]], bool]
Outcome = tuple[tuple[tuple[Slot, int], ...], Slot | None, int]  # (view, withheld slot, honest output)


def _bern(p: Fraction) -> list[tuple[int, Fraction]]:
    return [(v, q) for v, q in ((0, 1 - p), (1, p)) if q]


def _geometric(gamma: Fraction, N: int) -> list[tuple[int, Fraction]]:
    out = [(r, gamma * (1 - gamma) ** (r - 1)) for r in range(1, N + 1)]
    out.append((N + 1, (1 - gamma) ** N))  # r > N
    return out


def _p1(values: tuple[int, ...], f: Callable[[int], int]) -> Fraction:
    return Fraction(sum(f(v) for v in values), len(values))


def xor_real_distribution(
    proto: LockedXor, corrupted: int, adv_input: int, honest_input: int, decide: Decide
) -> dict[Outcome, Fraction]:
    """Exact joint distribution of (view, withheld slot, honest output), real world."""
    gamma = Fraction(proto.gamma).limit_denominator(10**6)
    N = proto.N
    x, y = (adv_input, honest_input) if corrupted == 1 else (honest_input, adv_input)
    fxy = f_xor(x, y)
    # Distributions of dummy values.
    p_a = _p1(XOR_Y, lambda yh: f_xor(x, yh))  # P1's dummy f(x, y_hat)
    p_b = _p1(XOR_X, lambda xh: f_xor(xh, y))  # P2's dummy f(x_hat, y)
    dist: dict[Outcome, Fraction] = {}

    def add(key: Outcome, p: Fraction) -> None:
        dist[key] = dist.get(key, Fraction(0)) + p

    def honest_value(round_: int, r: int, dummy_p: Fraction) -> list[tuple[int, Fraction]]:
        # The honest party's value after round `round_` (0 = self-chosen round-0 value).
        if round_ >= r and round_ >= 1:
            return [(fxy, Fraction(1))]
        return _bern(dummy_p)

    for r, pr in _geometric(gamma, N):
        # Recurse over rounds with the adversary's view.
        def walk(ell: int, view: tuple[tuple[Slot, int], ...], p: Fraction) -> None:
            if ell > N:
                for o, q in honest_value(N, r, p_b if corrupted == 1 else p_a):
                    add((view, None, o), p * q)
                return
            if corrupted == 1:
                # Slot (1, ell): honest P2 releases a_ell to P1.
                vals = [(fxy, Fraction(1))] if ell >= r else _bern(p_a)
                for a, qa in vals:
                    v2 = view + (((1, ell), a),)
                    if decide((2, ell), v2):
                        for o, q in honest_value(ell - 1, r, p_b):
                            add((v2, (2, ell), o), p * qa * q)
                    else:
                        walk(ell + 1, v2, p * qa)
            else:
                # Slot (1, ell): corrupted P2 decides whether to release a_ell.
                if decide((1, ell), view):
                    for o, q in honest_value(ell - 1, r, p_a):
                        add((view, (1, ell), o), p * q)
                    return
                vals = [(fxy, Fraction(1))] if ell >= r else _bern(p_b)
                for b, qb in vals:
                    walk(ell + 1, view + (((2, ell), b),), p * qb)

        walk(1, (), pr)
    return dist


def xor_ideal_distribution(
    proto: LockedXor, corrupted: int, adv_input: int, honest_input: int, decide: Decide
) -> dict[Outcome, Fraction]:
    """Exact joint distribution of the GHKL simulator's output, ideal world."""
    gamma = Fraction(proto.gamma).limit_denominator(10**6)
    dists = solve_withhold_distributions(gamma)
    if dists is None:
        raise ValueError("gamma > 1/5: the simulator does not exist")
    N = proto.N
    if corrupted == 1:
        x, y = adv_input, honest_input
    else:
        x, y = honest_input, adv_input
    fxy = f_xor(x, y)
    p_a = _p1(XOR_Y, lambda yh: f_xor(x, yh))
    p_b = _p1(XOR_X, lambda xh: f_xor(xh, y))
    dist: dict[Outcome, Fraction] = {}

    def add(key: Outcome, p: Fraction) -> None:
        dist[key] = dist.get(key, Fraction(0)) + p

    for r, pr in _geometric(gamma, N):

        def walk(ell: int, view: tuple[tuple[Slot, int], ...], p: Fraction) -> None:
            if ell > N:
                add((view, None, fxy), p)  # T was queried with the adversary's input
                return
            if corrupted == 1:
                vals = [(fxy, Fraction(1))] if ell >= r else _bern(p_a)
                for a, qa in vals:
                    v2 = view + (((1, ell), a),)
                    if decide((2, ell), v2):
                        if ell >= r:
                            add((v2, (2, ell), fxy), p * qa)
                        else:
                            for xp, qx in dists[(x, a)].items():
                                if qx:
                                    add((v2, (2, ell), f_xor(xp, y)), p * qa * qx)
                    else:
                        walk(ell + 1, v2, p * qa)
            else:
                if decide((1, ell), view):
                    if ell > r:
                        add((view, (1, ell), fxy), p)
                    else:
                        for yh in XOR_Y:
                            add((view, (1, ell), f_xor(x, yh)), p * Fraction(1, len(XOR_Y)))
                    return
                vals = [(fxy, Fraction(1))] if ell >= r else _bern(p_b)
                for b, qb in vals:
                    walk(ell + 1, view + (((2, ell), b),), p * qb)

        walk(1, (), pr)
    return dist


def statistical_distance(p: dict[Any, Fraction], q: dict[Any, Fraction]) -> Fraction:
    keys = set(p) | set(q)
    return sum((abs(p.get(k, Fraction(0)) - q.get(k, Fraction(0))) for k in keys), Fraction(0)) / 2


def random_decide(seed: int, abort_prob: float = 0.25) -> Decide:
    """A deterministic adaptive strategy: a pseudo-random function of the view."""
    import hashlib

    def decide(slot: Slot, view: tuple[tuple[Slot, int], ...]) -> bool:
        h = hashlib.sha256(repr((seed, slot, view)).encode()).digest()
        return int.from_bytes(h[:8], "big") / 2**64 < abort_prob

    return decide


def xor_fairness_error(proto: LockedXor, corrupted: int, adv_input: int, honest_input: int, decide: Decide) -> Fraction:
    return statistical_distance(
        xor_real_distribution(proto, corrupted, adv_input, honest_input, decide),
        xor_ideal_distribution(proto, corrupted, adv_input, honest_input, decide),
    )


def xor_error_bound(proto: LockedXor) -> Fraction:
    """Pr[r > N] = (1 - gamma)^N."""
    gamma = Fraction(proto.gamma).limit_denominator(10**6)
    return (1 - gamma) ** proto.N
