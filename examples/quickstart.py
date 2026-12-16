"""Run both fair protocols in the hybrid model and in the real world."""

import random

from q2pc import RealEmbeddedXor, RealMillionaires, RealParams, embedded_xor_hybrid, millionaires_hybrid
from q2pc.protocols.functions import f_gt, f_xor

rng = random.Random(2024)

print("== Millionaires' problem, hybrid model (Pi^QMP_Fair) ==")
mp = millionaires_hybrid(N=8, kappa=16)
for i, j in [(5, 3), (2, 7), (4, 4)]:
    r = mp.run(i, j, rng=rng)
    print(f"  i={i} j={j}: P1 -> {r.out1}, P2 -> {r.out2}   (expected {f_gt(i, j)})")
print(f"  forgery bound N(d+1)/q = {mp.forgery_bound:.2e}")

print("\n== Millionaires' problem, real world (commitments + GMW + Pi_QZKP + superdense) ==")
real = RealMillionaires(N=6, params=RealParams(kappa=16))
r = real.run(4, 2, rng=rng)
print(f"  i=4 j=2: P1 -> {r.out1}, P2 -> {r.out2}")
for k, v in r.meta.items():
    print(f"  {k}: {v}")

print("\n== Embedded-XOR function, hybrid model (Pi^QEP_Fair) ==")
xp = embedded_xor_hybrid(N=24, kappa=16)
for x in range(3):
    for y in range(2):
        r = xp.run(x, y, rng=rng)
        expected, rr = f_xor(x, y), r.meta["r"]
        print(f"  x{x + 1} y{y + 1}: P1 -> {r.out1}, P2 -> {r.out2}   (expected {expected}, revealed in round {rr})")

print("\n== Embedded-XOR function, real world (ShareGen_XOR by GMW + superdense) ==")
rx = RealEmbeddedXor(N=16, params=RealParams(kappa=16))
r = rx.run(2, 1, rng=rng)
print(f"  x3 y2: P1 -> {r.out1}, P2 -> {r.out2}   ({r.meta['and_gates']} AND gates)")
