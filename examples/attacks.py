"""Quantum attacks on the shares, and what the honest party does about them.

A small field (q = 2^4) is used on purpose so that the (d+1)/q bound is visible.
"""

import random

import numpy as np

from q2pc.crypto.amd import AMDCode
from q2pc.crypto.gf2k import GF2k
from q2pc.protocols import adversary as adv
from q2pc.protocols.hybrid import millionaires_hybrid
from q2pc.quantum.bell import apply_pauli, bell_measure, prepare_bell
from q2pc.quantum.simulator import QuantumSystem
from q2pc.quantum.transport import REJECT, MessageAlphabet, gen, verify

rng = random.Random(7)

print("Proposition 1: without authentication a Pauli attack always succeeds")
qs = QuantumSystem(np.random.default_rng(0))
a, b = prepare_bell(qs, (0, 0))  # encodes the bit 0
apply_pauli(qs, a, (0, 1))
print(f"  encoded (0,0), received {bell_measure(qs, a, b)}  -> the receiver reads 1")

print("\nLemma 4(b): with the AMD code the same attack is caught except w.p. <= (d+1)/q")
code = AMDCode(GF2k(4), 1)
alph = MessageAlphabet.standard(code, [0, 1, None])
trials, wrong = 4000, 0
for _ in range(trials):
    sh = gen(qs, alph, 0, rng=rng)
    apply_pauli(qs, sh.sender_halves[0], (1, 0))  # turns label X_0 into X_1
    v = verify(qs, alph, sh.sender_halves, sh.receiver_halves)
    wrong += v is not REJECT and v != 0
print(
    f"  wrong value accepted in {wrong}/{trials} = {wrong / trials:.4f}  (bound {code.forgery_bound:.4f};"
    f" exact for this error: {len(code.accepting_randomness((0,), (1, 0, 0)))}/16)"
)

print("\nTheorems 1-2 in the protocol: corrupted P1 attacks the round-3 share (i=2, j=3)")
proto = millionaires_hybrid(4, kappa=4)
attacks = {
    "Pauli": lambda: adv.PauliForgery(rounds={3}),
    "fresh qubits": lambda: adv.FreshQubitAttack({3}),
    "entangling unitary": lambda: adv.EntanglingAttack({3}, np.random.default_rng(rng.getrandbits(32)), width=4),
    "swap rounds 1 and 3": lambda: adv.SwapHalvesAttack(1, 3),
}
for name, make in attacks.items():
    detected = accepted_wrong = 0
    for _ in range(300):
        r = proto.run(2, 3, adversary=make(), corrupted=1, rng=rng)
        detected += r.forgery
        accepted_wrong += bool(r.meta.get("accepted_wrong"))
    print(f"  {name:22s} detected {detected:3d}/300, wrong value accepted {accepted_wrong}/300")
