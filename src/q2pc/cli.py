"""Command-line interface: ``q2pc <command>`` (or ``python -m q2pc``)."""

from __future__ import annotations

import argparse
import random
import sys
import time
from fractions import Fraction

import numpy as np

from q2pc.analysis import fairness, ghkl
from q2pc.ot.base import IdealOT
from q2pc.ot.crepeau import CrepeauOT
from q2pc.protocols import adversary as adv
from q2pc.protocols.hybrid import embedded_xor_hybrid, millionaires_hybrid
from q2pc.protocols.locked import LockedXor
from q2pc.protocols.real import RealEmbeddedXor, RealMillionaires, RealParams


def _rng(seed: int | None) -> random.Random:
    return random.Random(seed) if seed is not None else random.SystemRandom()


def _ot(name: str, seed: int | None):  # type: ignore[no-untyped-def]
    return CrepeauOT(rng=_rng(seed)) if name == "quantum" else IdealOT()


def cmd_millionaires(a: argparse.Namespace) -> int:
    rng = _rng(a.seed)
    t = time.perf_counter()
    if a.real:
        proto = RealMillionaires(a.N, RealParams(kappa=a.kappa, d=a.d), _ot(a.ot, a.seed))
        res = proto.run(a.i, a.j, rng=rng)
        mode = f"real world (G realized by commitments + GMW over {a.ot} OT + Pi_QZKP)"
    else:
        proto_h = millionaires_hybrid(a.N, a.kappa, a.d)
        res = proto_h.run(a.i, a.j, rng=rng)
        mode = "QShareGen-hybrid model (Bell-AMD shares)"
    dt = time.perf_counter() - t
    print(f"Millionaires' problem, N = {a.N}, {mode}")
    print(f"  P1 holds x_{a.i}, P2 holds y_{a.j}")
    print(f"  P1 outputs {res.out1}, P2 outputs {res.out2}   (f_GT = [i > j] = {int(a.i > a.j)})")
    for k, v in res.meta.items():
        if k not in ("messages",):
            print(f"  {k}: {v}")
    print(f"  time: {dt:.2f}s")
    return 0


def cmd_xor(a: argparse.Namespace) -> int:
    rng = _rng(a.seed)
    if a.real:
        proto = RealEmbeddedXor(a.N, RealParams(kappa=a.kappa, d=a.d), _ot(a.ot, a.seed), lam=a.lam)
        res = proto.run(a.x, a.y, rng=rng)
    else:
        res = embedded_xor_hybrid(a.N, a.kappa, a.d).run(a.x, a.y, rng=rng)
    print(f"Embedded-XOR function, N = {a.N} rounds, inputs x{a.x + 1}, y{a.y + 1}")
    print(f"  P1 outputs {res.out1}, P2 outputs {res.out2}   (f = [i != j] = {int(a.x != a.y)})")
    if "r" in res.meta:
        print(f"  revelation round (dealer-private): r = {res.meta['r']}")
    return 0


ATTACKS = {
    "pauli": lambda rounds, rng: adv.PauliForgery(rounds=rounds),
    "fresh": lambda rounds, rng: adv.FreshQubitAttack(rounds),
    "entangle": lambda rounds, rng: adv.EntanglingAttack(rounds, np.random.default_rng(rng.getrandbits(32))),
    "swap": lambda rounds, rng: adv.SwapHalvesAttack(min(rounds), max(rounds) + 1),
}


def cmd_attack(a: argparse.Namespace) -> int:
    rng = _rng(a.seed)
    proto = millionaires_hybrid(a.N, a.kappa, a.d)
    accepted = detected = 0
    for _ in range(a.trials):
        att = ATTACKS[a.kind]({a.round}, rng)
        res = proto.run(a.i, a.j, adversary=att, corrupted=1, rng=rng)
        if res.forgery:
            detected += 1
        elif res.meta.get("accepted_wrong"):
            accepted += 1
    bound = proto.code.forgery_bound
    print(f"Attack '{a.kind}' by P1 on round {a.round}, kappa = {a.kappa}, d = {a.d}, {a.trials} trials")
    print(f"  detected forgeries:        {detected}")
    print(f"  wrong value accepted:      {accepted}  (rate {accepted / a.trials:.4f})")
    print(f"  per-share bound (d+1)/q:   {bound:.4f}")
    return 0


def cmd_fairness(a: argparse.Namespace) -> int:
    print(f"Proposition 2 (Pi^lock_GT), exhaustive over all deterministic adversaries, N <= {a.N}:")
    for n in range(1, a.N + 1):
        chk = fairness.check_gt_fairness(n)
        print(f"  N = {n}: {chk.cases} executions, mismatches = {len(chk.mismatches)}")
    gamma = Fraction(a.gamma)
    proto = LockedXor(a.xor_rounds, float(gamma))
    worst = Fraction(0)
    for corrupted in (1, 2):
        for seed in range(a.strategies):
            d = fairness.random_decide(seed, 0.3)
            for adv_in in (0, 1, 2) if corrupted == 1 else (0, 1):
                for h in (0, 1) if corrupted == 1 else (0, 1, 2):
                    worst = max(worst, fairness.xor_fairness_error(proto, corrupted, adv_in, h, d))
    bound = fairness.xor_error_bound(proto)
    print(f"Theorem 8 (Pi^lock_XOR), gamma = {gamma}, N = {a.xor_rounds}, {a.strategies} strategies per side:")
    print(f"  worst exact statistical distance = {float(worst):.6f}  <=  (1-gamma)^N = {float(bound):.6f}")
    return 0


def cmd_ghkl(a: argparse.Namespace) -> int:
    gamma = Fraction(a.gamma)
    sol = ghkl.solve_withhold_distributions(gamma)
    if sol is None:
        print(f"gamma = {gamma}: no non-negative solution (the simulator needs gamma <= 1/5)")
        return 1
    print(f"gamma = {gamma}: distributions X_(x,a) over (x1, x2, x3)")
    for (x, val), dist in sorted(sol.items()):
        print(f"  X_(x{x + 1}, a={val}) = " + ", ".join(str(dist[k]) for k in sorted(dist)))
    print(f"  verified: {ghkl.check_solution(gamma, sol)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="q2pc", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--kappa", type=int, default=16, help="field size q = 2^kappa (even)")
        sp.add_argument("--d", type=int, default=1, help="AMD message length (odd)")
        sp.add_argument("--seed", type=int, default=None)
        sp.add_argument("--real", action="store_true", help="run the real-world protocol (no dealer)")
        sp.add_argument("--ot", choices=["ideal", "quantum"], default="ideal")

    m = sub.add_parser("millionaires", help="run the fair millionaires' protocol")
    m.add_argument("--N", type=int, default=8)
    m.add_argument("--i", type=int, required=True)
    m.add_argument("--j", type=int, required=True)
    common(m)
    m.set_defaults(func=cmd_millionaires)

    x = sub.add_parser("xor", help="run the fair embedded-XOR protocol")
    x.add_argument("--N", type=int, default=24)
    x.add_argument("--x", type=int, choices=[0, 1, 2], required=True)
    x.add_argument("--y", type=int, choices=[0, 1], required=True)
    x.add_argument("--lam", type=int, default=40)
    common(x)
    x.set_defaults(func=cmd_xor)

    at = sub.add_parser("attack", help="measure forgery detection against quantum attacks")
    at.add_argument("--kind", choices=sorted(ATTACKS), default="pauli")
    at.add_argument("--N", type=int, default=4)
    at.add_argument("--i", type=int, default=2)
    at.add_argument("--j", type=int, default=3)
    at.add_argument("--round", type=int, default=3)
    at.add_argument("--trials", type=int, default=200)
    at.add_argument("--kappa", type=int, default=4)
    at.add_argument("--d", type=int, default=1)
    at.add_argument("--seed", type=int, default=None)
    at.set_defaults(func=cmd_attack)

    f = sub.add_parser("fairness", help="exact verification of Proposition 2 and Theorem 8")
    f.add_argument("--N", type=int, default=4)
    f.add_argument("--xor-rounds", type=int, default=6)
    f.add_argument("--gamma", default="1/5")
    f.add_argument("--strategies", type=int, default=20)
    f.set_defaults(func=cmd_fairness)

    g = sub.add_parser("ghkl", help="solve the GHKL linear system for the embedded-XOR simulator")
    g.add_argument("--gamma", default="1/5")
    g.set_defaults(func=cmd_ghkl)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
