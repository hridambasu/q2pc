# q2pc: fair two-party computation from quantum one-wayness

[![CI](https://github.com/hridambasu/q2pc/actions/workflows/ci.yml/badge.svg)](https://github.com/hridambasu/q2pc/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

This is a reference implementation of the paper

> **Complete Fairness in Secure Two-Party Computation from Quantum One-Wayness**
> Arpita Maitra, Goutam Paul, Asim K. Pal, Asmita Samanta, Hridam Basu

The paper's protocols give **complete fairness**: if one party learns the output, so does the other. They are secure against quantum polynomial-time adversaries for two classes of functions. The first is the millionaires' problem and every function over polynomial-size domains without an embedded XOR. The second is the Gordon–Hazay–Katz–Lindell function, which has an embedded XOR. The output shares travel as halves of Bell pairs. A keyless algebraic manipulation detection (AMD) code inside the Bell indices authenticates them, with no MAC keys.

The repository runs every layer of the construction end to end:

* the **hybrid-model** protocols, where a trusted dealer hands out Bell-AMD shares;
* the **real-world** protocols, where the dealer is replaced by:
  * commitments;
  * secure two-party computation over (quantum) oblivious transfer;
  * a zero-knowledge argument built from a masked sumcheck and a post-quantum polynomial commitment;
  * superdense coding of the output shares.

The quantum part is simulated exactly. The fairness claims are checked with exact rational arithmetic.

```
$ q2pc millionaires --N 8 --i 5 --j 3 --real --kappa 16
Millionaires' problem, N = 8, real world (G realized by commitments + GMW over ideal OT + Pi_QZKP)
  P1 holds x_5, P2 holds y_3
  P1 outputs 1, P2 outputs 1   (f_GT = [i > j] = 1)
  gf_evaluations: 16
  and_gates: 4496
  ots: 8992
  zk_proof_P1_field_elements: 3394
  zk_proof_P2_field_elements: 3394
  time: 0.31s
```

---

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [What is implemented](#what-is-implemented)
- [How it fits together](#how-it-fits-together)
- [Verification](#verification)
- [Security scope](#security-scope)
- [Repository layout](#repository-layout)
- [Citation](#citation)

## Installation

```bash
git clone https://github.com/hridambasu/q2pc
cd q2pc
pip install -e ".[dev]"     # Python >= 3.10; the only runtime dependency is numpy
pytest                      # about 30 s
```

## Quick start

### Command line

```bash
# Millionaires' problem in the hybrid model (trusted dealer distributes Bell-AMD shares)
q2pc millionaires --N 8 --i 5 --j 3

# ...and in the real world, with Crepeau's quantum OT under the two-party computation
q2pc millionaires --N 4 --i 3 --j 2 --real --ot quantum

# The function with an embedded XOR (x in {0,1,2}, y in {0,1})
q2pc xor --x 2 --y 1 --N 24
q2pc xor --x 0 --y 0 --N 16 --real

# Quantum attacks on the shares, in a deliberately small field (q = 16) so that the
# (d+1)/q bound is visible: pauli | fresh | entangle | swap
q2pc attack --kind entangle --trials 300

# Exact fairness verification: Proposition 2 (exhaustive) and Theorem 8 (exact distributions)
q2pc fairness

# The GHKL linear system behind the embedded-XOR simulator (feasible iff gamma <= 1/5)
q2pc ghkl --gamma 1/5
q2pc ghkl --gamma 1/4
```

### Python

```python
import random
from q2pc import millionaires_hybrid, RealMillionaires, RealParams
from q2pc.protocols import adversary as adv

# Hybrid model: Pi^QMP_Fair
proto = millionaires_hybrid(N=8, kappa=16, d=1)
res = proto.run(5, 3)
assert res.out1 == res.out2 == 1

# A corrupted P1 applies a Pauli to its halves in round 3; P2 detects the forgery
res = proto.run(2, 3, adversary=adv.PauliForgery(rounds={3}), corrupted=1)
assert res.forgery and res.out2 == 0          # P2 falls back to def_2(3) = 0

# A corrupted P2 aborts from round 2 on; P1 outputs def_1(2) = f_GT(x_5, y_1)
res = proto.run(5, 4, adversary=adv.StrategyAdversary(decide=adv.abort_at_round(2)), corrupted=2)
assert res.out1 == 1

# Real world: commitments + GMW + Pi_QZKP + superdense transport
real = RealMillionaires(N=6, params=RealParams(kappa=16))
res = real.run(4, 6, rng=random.Random(1))
assert res.out1 == res.out2 == 0
```

The [`examples/`](examples) folder has three scripts that print their results:

* `quickstart.py` runs both protocols in both models.
* `attacks.py` runs every attack against both transports.
* `fairness.py` reproduces the fairness checks.

## What is implemented

| Paper | Code |
|---|---|
| Bell states, Pauli action (Lemma 1), Bell measurement | `q2pc.quantum.bell` |
| Exact mixed-state simulator with lazily merged subsystems | `q2pc.quantum.simulator` |
| AMD code `tag(x, r) = r^(d+2) + Σ x_t r^t`, AMD bound (Lemma 3), F₂-linear map ι | `q2pc.crypto.amd`, `q2pc.crypto.gf2k` |
| Bell-AMD encoding: Gen / Release / Verify (Lemma 4) | `q2pc.quantum.transport` |
| Bell twirl lemma (Lemma 2), fresh-qubit illustration | `q2pc.analysis.quantum_checks` |
| Locked-message protocols Π^lock_GT and Π^lock_⊕ | `q2pc.protocols.locked` |
| QShareGen + Π^QMP_Fair (Algorithms 1, 2) | `q2pc.protocols.hybrid.millionaires_hybrid` |
| QEShareGen + Π^QEP_Fair (Algorithms 5, 6) | `q2pc.protocols.hybrid.embedded_xor_hybrid` |
| Straight-line simulators (Proposition 2, Theorem 8) | `q2pc.analysis.simulators` |
| GHKL linear system for the embedded-XOR simulator (not mechanized in the paper) | `q2pc.analysis.ghkl` |
| Exact fairness verification | `q2pc.analysis.fairness` |
| Comparison circuit, eq. (3) | `q2pc.mpc.gadgets.greater_than` |
| GMW on XOR shares with the masked AND gadget (Appendix C.2) | `q2pc.mpc.gmw` |
| F_cGF and ShareGen_⊕ as circuits (Appendices C.3, D) | `q2pc.mpc.functionalities` |
| Crépeau's quantum OT from bit commitment (Appendix A.8) | `q2pc.ot.crepeau` |
| R_cons (Definition 3), arithmetization, Π_QZKP (Algorithm 8) | `q2pc.zk.qzkp` |
| Hash-based hiding polynomial commitment (Appendix E.4 (i)) | `q2pc.zk.pcs`, `q2pc.zk.merkle` |
| Real-world π^ρ for f_GT (Algorithms 3, 4) | `q2pc.protocols.real.RealMillionaires` |
| Real-world π_⊕ (Appendix D) | `q2pc.protocols.real.RealEmbeddedXor` |

[`docs/paper-map.md`](docs/paper-map.md) maps every numbered statement of the paper to the code and the test that exercises it. It includes the Lean 4 declaration names from Appendix F. [`docs/architecture.md`](docs/architecture.md) describes the design.

## How it fits together

```
                    ┌──────────────── hybrid model ────────────────┐
  inputs ──► QShareGen (trusted dealer) ──► Bell-AMD shares |g_c⟩ ──► round-by-round release
                    │  messages of Π^lock          A → sender, B → receiver       verify tag, defaults on abort
                    └───────────────────────────────────────────────┘
                                         │  Theorem 4 (sequential composition)
                    ┌──────────────── real world ───────────────────┐
  inputs ──► per-round inputs ──► F_com: hiding PCS commitments (cm_u, cm_v)
             (Algorithm 3)   ──► F_cGF: GMW over OT computes ι(Enc(X_b; r)) as σ_S ⊕ σ_R
                             ──► F_ZK : Π_QZKP proves R_cons on cm_u, cm_v
                             ──► superdense transport: receiver sends |Φ⁺⟩ halves, sender applies P_σS
                    └───────────────────────────────────────────────┘
```

**Why Bell pairs need an AMD code.** Entanglement hides a share from both parties until it is delivered. It does not authenticate the share: a Pauli `X^u Z^v` on one half turns any Bell state into any other (Lemma 1). Proposition 1 shows the resulting deterministic forgery, and `tests/test_quantum.py` reproduces it. The Bell twirl lemma says that any operation by the sender, even one entangled with its memory, acts on the decoded codeword as an additive error that does not depend on the codeword. The AMD bound then caps the acceptance probability at `(d+1)/q`. Both statements are checked numerically, including for arbitrary Kraus maps that enlarge the side register.

**Why the defaults matter.** The rule "P₁ outputs 1 if P₂ aborts before round i" looks natural, but no simulator can produce it (Remark 1). The defaults of Algorithm 2 can be simulated. The exhaustive check confirms this over every deterministic adversary.

**Why R_cons has six constraints.** Without (C6), a party could place its real input in round 1 and learn the output first (proof of Theorem 5). `EarlyPlacementAdversary` tries exactly this, and the zero-knowledge argument rejects it. `BinarySearchAdversary` uses in-range values in several rounds and is rejected as well.

## Verification

The test suite (`pytest`, 129 tests) covers the following.

* **Algebra.**
  * Irreducibility of every built-in field modulus.
  * Lemma 3, checked exhaustively in GF(2⁴) for d = 1, 3, including a case where the bound is attained.
  * Linearity of ι.
* **Quantum.**
  * Lemma 1.
  * Proposition 1.
  * Lemma 2 for L ∈ {1, 2, 3}, with random CPTP maps on A ⊗ W → A ⊗ W′.
  * Lemma 4 (a), (b), (c).
  * The empirical forgery rate against the exact AMD key count.
* **Fairness.**
  * Proposition 2: real and ideal executions agree exactly over every deterministic adversary for N ≤ 5. That is 16,214 executions per run of the test file.
  * Theorem 8: exact statistical distance ≤ (1−γ)^N for many adaptive strategies.
  * The GHKL system is feasible exactly when γ ≤ 1/5.
* **MPC.**
  * The comparison circuit, exhaustively.
  * The AND gadget: correctness, leakage of the unmasked version, hiding of the masked one.
  * GMW over ideal and quantum OT.
  * The BB84 channel cross-checked against the qubit simulator.
* **Zero knowledge.**
  * Completeness for N up to 11.
  * Rejection of each kind of inconsistent input: (C1/C2), (C3), (C4), (C6).
  * Tampered sumcheck messages are rejected.
  * Tampered or mismatched openings of the polynomial commitment are rejected.
* **End to end.**
  * Both real-world protocols with honest parties.
  * Aborts at every round.
  * Pauli and entangling attacks on the superdense transport.
  * Inconsistent inputs caught by the argument.

| Parameter | Default | Meaning |
|---|---|---|
| `kappa` | 16 | field GF(2^κ); per-share forgery bound (d+1)/2^κ. Must be even; the paper takes κ ≥ λ |
| `d` | 1 | AMD message length (odd) |
| `N` | — | domain size (millionaires) / number of rounds (embedded XOR, N = ω(log λ)) |
| `gamma` | 1/5 | geometric parameter of the revelation round |
| `lam` | 40 | rejection-sampling tries in ShareGen_⊕ (error ≤ N(3/8)^λ) |
| `ZKParams.p` | 2¹²⁷ − 1 | prime field of Π_QZKP |
| `ZKParams.pcs_queries` | 40 | opened columns = random pads per committed row |

Typical costs, measured with `kappa = 16, d = 1` (L = 24 Bell pairs per share) and ideal OT:

| Protocol | N | AND gates | OTs | ZK proof (field elements) | time |
|---|---|---|---|---|---|
| real millionaires | 4 | 2,224 | 4,448 | 2,749 | 0.2 s |
| real millionaires | 8 | 4,496 | 8,992 | 3,394 | 0.3 s |
| real millionaires | 16 | 9,088 | 18,176 | 10,735 | 0.9 s |
| real embedded XOR | 16 | 14,546 | 29,092 | — | 0.2 s |

With Crépeau's quantum OT (n = 96), the N = 4 millionaires run sends about 854,000 BB84 qubits and takes about 3 s.

## Security scope

The repository follows the paper's own split between what is proved and what is assumed.

* **Hybrid model.** The adversaries are arbitrary and can be quantum. A corrupted party can:
  * substitute its input;
  * abort adaptively;
  * apply any unitary or Kraus map to its halves;
  * entangle its halves with its memory;
  * swap halves between slots;
  * replace halves with fresh qubits.

  The simulator works on actual density matrices, so every such attack is executed exactly rather than approximated.
* **Real world.**
  * The two-party computation is GMW with masked AND gadgets. It is secure against semi-honest parties in the OT-hybrid model.
  * Corollary 2 obtains malicious security with a generic compiler. That compiler is not implemented here.
  * Crépeau's OT is implemented with a pluggable commitment scheme; the default is salted SHA3-256. A simulation-based proof against quantum adversaries needs extractable and equivocal commitments, as the paper notes.
* **Linking the argument to the execution** (Appendix E.7). The paper states this as a requirement on the instantiation. Here, the honest parties and the provided adversaries feed GF exactly their committed values.
* **Zero-knowledge argument.**
  * The polynomial commitment is a hiding Ligero-style construction over F_p with Merkle-committed columns, and it is opened once per commitment.
  * Its soundness error is about (1 − δ)^t for t opened columns. Raise `pcs_queries` for a stronger guarantee.
  * The arithmetic knowledge error is ((d+2)μ + m + 4)/p (Theorem 9(b)); `qzkp.knowledge_error` reports it.

This is research code meant to make the construction concrete and checkable. It is not hardened for production use: there are no constant-time guarantees, and it has no networking layer.

## Repository layout

```
src/q2pc/
  crypto/      gf2k.py (GF(2^κ)), amd.py (AMD code, ι)
  quantum/     simulator.py, bell.py, transport.py (Bell-AMD, superdense)
  protocols/   functions.py, locked.py, hybrid.py, real.py, adversary.py
  analysis/    simulators.py, fairness.py, ghkl.py, quantum_checks.py
  mpc/         circuit.py, gadgets.py, gmw.py, functionalities.py
  ot/          base.py, crepeau.py, commitments.py
  zk/          transcript.py, merkle.py, pcs.py, poly.py, qzkp.py
  cli.py
tests/         one file per layer
examples/      runnable scripts
docs/          architecture and paper-to-code map
```

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{maitra-paul-pal-samanta-basu-fair-q2pc,
  title  = {Complete Fairness in Secure Two-Party Computation from Quantum One-Wayness},
  author = {Maitra, Arpita and Paul, Goutam and Pal, Asim K. and Samanta, Asmita and Basu, Hridam},
  note   = {Reference implementation: https://github.com/hridambasu/q2pc}
}
```

## License

MIT. See [LICENSE](LICENSE).
