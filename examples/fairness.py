"""Exact fairness checks: Proposition 2, Remark 1, the GHKL system and Theorem 8."""

from fractions import Fraction

from q2pc.analysis import fairness, ghkl
from q2pc.protocols.locked import LockedXor

print("Proposition 2: real vs ideal over every deterministic adversary of Pi^lock_GT")
for N in range(1, 6):
    chk = fairness.check_gt_fairness(N)
    print(f"  N={N}: {chk.cases:6d} executions, mismatches: {len(chk.mismatches)}")

naive, achievable = fairness.naive_default_counterexample(5)
print(f"\nRemark 1: naive default gives {naive}; the ideal world allows only {achievable}")

print("\nGHKL linear system for the embedded-XOR simulator")
for g in (Fraction(1, 10), Fraction(1, 5), Fraction(21, 100), Fraction(1, 4)):
    print(f"  gamma = {g}: {'feasible' if ghkl.feasible(g) else 'infeasible'}")

print("\nTheorem 8: exact statistical distance between real and ideal (gamma = 1/5)")
for N in (4, 6, 8):
    proto = LockedXor(N, 0.2)
    worst = Fraction(0)
    for corrupted in (1, 2):
        for seed in range(15):
            d = fairness.random_decide(seed, 0.3)
            for a in (0, 1, 2) if corrupted == 1 else (0, 1):
                for h in (0, 1) if corrupted == 1 else (0, 1, 2):
                    worst = max(worst, fairness.xor_fairness_error(proto, corrupted, a, h, d))
    print(f"  N={N}: worst {float(worst):.5f} <= (4/5)^N = {float(fairness.xor_error_bound(proto)):.5f}")
