# Architecture

The code is organised in the same three steps as the paper.

1. Protocols with complete fairness in a hybrid model.
2. Sub-protocols that replace the trusted dealer.
3. Their sequential composition.

## 1. Locked-message protocols and transports

The paper's key structural observation is Lemma 5. Every quantum protocol of the paper is a *transport* of a classical *locked-message protocol*. In such a protocol, a dealer fixes one message per slot `(w, ℓ)`, the message for receiver `P_w` in round `ℓ`. The only choice the sender of a slot has is whether to release it.

The code mirrors this.

* `protocols/locked.py` defines `LockedProtocol` with four parts:
  * the dealer;
  * which values are allowed in a slot;
  * the receiver's state update;
  * the default value used when a slot is not released.

  `LockedGT` and `LockedXor` are the two instances. `run_locked` executes a locked protocol against a classical adversary.
* `protocols/hybrid.py` implements `BellAMDTransport`, which works for any locked protocol. The dealer runs `Gen` for every slot. The sender returns its A-halves to release a slot. The receiver Bell-measures them and checks the AMD tag. A rejected share counts as "not released", and so does a value the slot does not allow.
* `protocols/real.py` replaces the dealer with the functionality G and moves the shares by superdense coding (Lemma 6).

Because all three share the `LockedProtocol` interface, the defaults are written once. The fairness analysis is also done once, on the locked protocol (`analysis/`), and Lemma 5 carries it over.

## 2. Exact quantum simulation

`quantum/simulator.QuantumSystem` stores the global state as a tensor product of groups of qubits. Each group has its own density matrix. A group is merged with another only when an operation acts on qubits from both. Qubits are split off again after they are measured.

Honest protocol runs therefore cost O(L) per share. An adversary can still apply arbitrary Kraus maps across halves of different slots and its own ancillas, and all of it is computed exactly. The simulator refuses to entangle more than 14 qubits in one group.

`analysis/quantum_checks.py` checks Lemma 2 directly with linear algebra. It does not use the simulator, so it is an independent check.

## 3. Fairness analysis

* **Proposition 2.** The adversary in Π^lock_GT learns a single bit. A deterministic adaptive strategy is therefore fully described by four things:
  * its input;
  * the round at which it aborts before seeing the bit;
  * the round at which it aborts after seeing 0;
  * the round at which it aborts after seeing 1.

  `analysis/fairness.check_gt_fairness` enumerates all such strategies and all honest inputs. For each one it compares the real execution with the straight-line simulator: the honest output and the adversary's view must be identical.
* **Theorem 8.** For Π^lock_⊕, `xor_real_distribution` and `xor_ideal_distribution` compute the exact joint distribution of three things, using `fractions.Fraction`:
  * the adversary's view;
  * the slot it withheld;
  * the honest output.

  Both walk a tree over the revelation round and the dummy values. The ideal side uses the distributions `X_{x,a}`, which `analysis/ghkl.py` obtains by solving the GHKL linear system exactly. The system has a non-negative solution if and only if γ ≤ 1/5.

## 4. Replacing the dealer

| Functionality | Realization | Module |
|---|---|---|
| F_com | Hiding tensor-query polynomial commitment, opened once | `zk/pcs.py` |
| F_cGF | GMW with masked AND gadgets over OT, on the comparison + AMD circuit | `mpc/` |
| F_ZK | Π_QZKP, made non-interactive with Fiat–Shamir (SHAKE-256) | `zk/qzkp.py` |
| ShareGen_⊕ | One GMW circuit: input check, bias-1/5 coins by rejection, dummies, AMD encodings | `mpc/functionalities.py` |
| OT | `IdealOT` or Crépeau's BB84 protocol with a pluggable commitment | `ot/` |

### Circuits

* All circuits use the free-XOR structure of GMW.
* Squaring and multiplication by a public constant in GF(2^κ) are F₂-linear, so they cost no AND gates.
* The AMD tag `r^{d+2} + Σ X_{b,t} r^t` is computed as `X_{0,t} r^t + b·((X_{1,t} − X_{0,t}) r^t)`. Choosing the label then costs κ AND gates per coordinate instead of a field multiplication.
* The comparison costs 3n − 1 AND gates. Its terms are mutually exclusive, so the outer OR becomes an XOR.

### Zero-knowledge argument

The committed objects are randomized extensions `ŵ(X) = w̃(X) + Σ c_t X_t(1 − X_t)`. Each is stored as its monomial coefficients in the basis `{1, X_t, X_t²}^μ`, arranged as a 3^{μ/2} × 3^{μ/2} matrix. An evaluation at a point is then a tensor query `q_rowᵀ M q_col`.

The commitment works as follows.

* Each row is extended by t random coefficients and Reed–Solomon encoded.
* The columns are hashed with fresh salts into a Merkle tree.
* An opening reveals two random combinations of rows, each masked by a random committed row: one for evaluation, one for proximity. It also reveals t columns.

The masking polynomial `p(X) = p₀ + Σ p_t(X_t)` is committed as a single row and opened with a general linear query.

The prover's sumcheck folds the tables of the multilinear parts and tracks the randomizer terms in closed form. The sum of the masking polynomial over the remaining cube is also computed in closed form.

There are three commitments, each opened exactly once at the final sumcheck point:

1. the per-round inputs, made in Algorithm 3;
2. the rest of the witness;
3. the masking polynomial.

## Adversaries

`protocols/adversary.Adversary` is the single interface for a corrupted party. It offers these hooks:

* `submit`: input substitution;
* `abort_share_generation`;
* `withhold`: adaptive aborts;
* `observe` / `receive`: the adversary's view;
* `release` / `tamper`: quantum operations on its halves;
* `holdings`: every A-half it holds, for reordering attacks.

`RealAdversary` adds control over the per-round inputs and over its proof.

The ready-made attacks are `PauliForgery`, `FreshQubitAttack`, `EntanglingAttack` (Haar-random unitaries on halves plus private ancillas), `SwapHalvesAttack`, `EarlyPlacementAdversary` and `BinarySearchAdversary`.
