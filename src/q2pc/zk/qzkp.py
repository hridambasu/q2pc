"""Pi_QZKP: a zero-knowledge argument for the input-consistency relation R_cons.

Appendix E.  Party P_a proves that its committed per-round inputs
``u_k`` (to its own output function) and ``v_k`` (to the other party's)
satisfy, for a one-hot ``e`` and some ``z in [z_1, z_N]``:

* ``v_k = z`` for all k                                      (C3, C4)
* ``u_k = z`` where ``e_k = 1``; ``u_k`` outside [z_1, z_N] elsewhere (C1, C2, C5)
* ``z = z_{k*}`` for the round ``k*`` with ``e_{k*} = 1``     (C6)

Definition 3 (constraints C1-C6) is arithmetized as in Appendix E.2: the
witness vectors are bit vectors ``u^(t), v^(t), a^(t), a'^(t), b^(t)`` and
``e, sigma, g``; m = 5 ell + 6 pointwise constraints Q_j of degree <= 2 are
batched into a zero-check, and the global constraints (sum e = 1, constancy of
v via Lemma 7, and sum e_k (z_k - v_k) = 0) are folded into one sumcheck
claim (eq. (4)).  Zero-knowledge comes from randomized extensions and a
masked sumcheck; polynomials are committed with :class:`TensorPCS`; the
interactive protocol is made non-interactive with Fiat-Shamir (Algorithm 8).

The statement's commitments ``cm_u, cm_v`` are produced *before* the
argument, in Algorithm 3, by :func:`commit_round_inputs`.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from q2pc.zk.pcs import Commitment, OpeningProof, PCSParams, TensorPCS, _ProverState
from q2pc.zk.poly import (
    as_matrix,
    eq_table,
    fold,
    mle_eval,
    monomial_coefficients,
    monomial_vector,
)
from q2pc.zk.transcript import P127, Transcript, lagrange_eval

SUMCHECK_DEGREE = 5  # individual degree of F (eq x Q_j(w^) with deg w^ = 2)


# --------------------------------------------------------------------------
# Public parameters and statement
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ZKParams:
    p: int = P127
    pcs_rate: int = 4
    pcs_queries: int = 40

    def pcs(self) -> PCSParams:
        return PCSParams(self.p, self.pcs_rate, self.pcs_queries)


@dataclass(frozen=True)
class Domain:
    """Public domain z_1 < ... < z_N of ell-bit integers with room below and above."""

    values: tuple[int, ...]
    ell: int

    def __post_init__(self) -> None:
        z = self.values
        if not z or any(a >= b for a, b in zip(z, z[1:])):
            raise ValueError("domain must be strictly increasing and non-empty")
        if not (0 < z[0] and z[-1] < (1 << self.ell) - 1):
            raise ValueError("need 0 < z_1 and z_N < 2^ell - 1 (garbage values must exist)")

    @classmethod
    def standard(cls, N: int) -> Domain:
        """z_k = k, garbage values 0 (below) and N + 1 (above): ell = ceil(log2(N + 2))."""
        ell = max(1, (N + 1).bit_length())
        return cls(tuple(range(1, N + 1)), ell)

    @property
    def N(self) -> int:
        return len(self.values)

    @property
    def mu(self) -> int:
        return max(1, (self.N - 1).bit_length())

    @property
    def size(self) -> int:
        return 1 << self.mu

    @property
    def z1(self) -> int:
        return self.values[0]

    @property
    def zN(self) -> int:
        return self.values[-1]

    def padded(self) -> list[int]:
        return list(self.values) + [self.zN] * (self.size - self.N)

    def below(self) -> int:
        """A garbage value in S_1 (below z_1)."""
        return 0

    def above(self) -> int:
        """A garbage value in S_2 (above z_N)."""
        return self.zN + 1


def _bits(value: int, ell: int) -> list[int]:
    return [(value >> t) & 1 for t in range(ell)]


def _bit_vectors(values: Sequence[int], ell: int) -> list[list[int]]:
    """[u^(0), ..., u^(ell-1)] with u_k = sum_t 2^t u^(t)_k."""
    return [[(v >> t) & 1 for v in values] for t in range(ell)]


# --------------------------------------------------------------------------
# Algorithm 3: committing to the per-round inputs (F_com)
# --------------------------------------------------------------------------
@dataclass
class CommittedInputs:
    """The prover's side of cm_u, cm_v: values, randomizers and PCS state."""

    u: list[int]  # padded, length 2^mu
    v: list[int]
    vectors: list[list[int]]  # u^(0..ell-1), v^(0..ell-1)
    randomizers: list[list[int]]
    commitment: Commitment
    state: _ProverState


def commit_round_inputs(
    domain: Domain, u: Sequence[int], v: Sequence[int], params: ZKParams, rng: random.Random
) -> CommittedInputs:
    """Commit bitwise to u = (u_k)_k and v = (v_k)_k (padded as in Appendix E.2)."""
    if len(u) != domain.N or len(v) != domain.N:
        raise ValueError("one value per round expected")
    for val in (*u, *v):
        if not 0 <= val < 1 << domain.ell:
            raise ValueError("per-round input does not fit in ell bits")
    pad = domain.size - domain.N
    up = list(u) + [0] * pad
    vp = list(v) + [v[0]] * pad
    vectors = _bit_vectors(up, domain.ell) + _bit_vectors(vp, domain.ell)
    com, state, rands = _commit_vectors(vectors, domain.mu, params, rng)
    return CommittedInputs(up, vp, vectors, rands, com, state)


def _commit_vectors(
    vectors: list[list[int]], mu: int, params: ZKParams, rng: random.Random
) -> tuple[Commitment, _ProverState, list[list[int]]]:
    p = params.p
    rands = [[rng.randrange(p) for _ in range(mu)] for _ in vectors]
    mu_rows = mu // 2
    mats = [as_matrix(monomial_coefficients(w, c, mu, p), mu, mu_rows) for w, c in zip(vectors, rands)]
    com, state = TensorPCS(params.pcs(), rng).commit(mats)
    return com, state, rands


# --------------------------------------------------------------------------
# The relation
# --------------------------------------------------------------------------
@dataclass
class Witness:
    """e (one-hot), sigma (garbage side) and g (garbage values), per Definition 3."""

    e: list[int]
    sigma: list[int]
    g: list[int]


def derive_witness(domain: Domain, u: Sequence[int], v: Sequence[int], target_round: int) -> Witness:
    """The honest witness for per-round inputs built as in Algorithm 3.

    ``target_round`` is 1-based (the party's real input index).  Padded
    positions get e = sigma = g = 0.
    """
    size = domain.size
    e = [0] * size
    e[target_round - 1] = 1
    sigma = [0] * size
    g = [0] * size
    for k in range(domain.N):
        if k != target_round - 1:
            g[k] = u[k]
            sigma[k] = int(u[k] > domain.zN)
    return Witness(e, sigma, g)


def check_relation(domain: Domain, u: Sequence[int], v: Sequence[int], w: Witness) -> bool:
    """Direct check of (C1)-(C6) over the integers (padded vectors)."""
    z = domain.padded()
    if any(x not in (0, 1) for x in w.e) or sum(w.e) != 1:
        return False
    for k in range(domain.size):
        if u[k] != w.e[k] * v[k] + (1 - w.e[k]) * w.g[k]:
            return False
        if v[k] != v[0] or not domain.z1 <= v[k] <= domain.zN:
            return False
        if w.sigma[k] not in (0, 1):
            return False
        if w.sigma[k] == 0 and not w.g[k] < domain.z1:
            return False
        if w.sigma[k] == 1 and not w.g[k] > domain.zN:
            return False
    return sum(ek * (zk - vk) for ek, zk, vk in zip(w.e, z, v)) == 0


def rcons_consequence(domain: Domain, u: Sequence[int], v: Sequence[int], w: Witness) -> tuple[int, int]:
    """If R_cons holds: (k*, z) with z = z_{k*} = v_1 = u_{k*}; garbage elsewhere."""
    k_star = w.e.index(1)
    z = v[0]
    assert z == domain.padded()[k_star] == u[k_star]
    return k_star + 1, z


def _witness_vectors(domain: Domain, v: Sequence[int], w: Witness, strict: bool = True) -> list[list[int]]:
    """[e, sigma, g, a^(t)..., a'^(t)..., b^(t)...] (range-proof bits).

    With ``strict=False`` out-of-range values are wrapped modulo 2^ell, which
    is what a cheating prover would have to do; the argument then rejects.
    """
    ell, z1, zN = domain.ell, domain.z1, domain.zN
    a = [vk - z1 for vk in v]
    ap = [zN - vk for vk in v]
    b = [(gk - zN - 1) if s else (z1 - 1 - gk) for gk, s in zip(w.g, w.sigma)]
    if strict:
        for x in (*a, *ap, *b):
            if not 0 <= x < 1 << ell:
                raise ValueError("witness violates a range constraint; no valid proof exists")
    mod = 1 << ell
    a, ap, b = [x % mod for x in a], [x % mod for x in ap], [x % mod for x in b]
    return [w.e, w.sigma, w.g] + _bit_vectors(a, ell) + _bit_vectors(ap, ell) + _bit_vectors(b, ell)


# --------------------------------------------------------------------------
# Arithmetization
# --------------------------------------------------------------------------
def _constraints(vals: Sequence[int], ell: int, z1: int, zN: int, p: int) -> list[int]:
    """Q_1, ..., Q_m on the values of all 5 ell + 3 vectors at one point.

    Order of ``vals``: u^(0..), v^(0..), e, sigma, g, a^(0..), a'^(0..), b^(0..).
    """
    uu = vals[0:ell]
    vv = vals[ell : 2 * ell]
    e, s, g = vals[2 * ell : 2 * ell + 3]
    off = 2 * ell + 3
    aa = vals[off : off + ell]
    ap = vals[off + ell : off + 2 * ell]
    bb = vals[off + 2 * ell : off + 3 * ell]
    u = sum(x << t for t, x in enumerate(uu))
    v = sum(x << t for t, x in enumerate(vv))
    qs = [x * (x - 1) for x in (e, s, *uu, *vv, *aa, *ap, *bb)]
    qs.append(u - e * v - (1 - e) * g)  # (C2)
    qs.append(v - z1 - sum(x << t for t, x in enumerate(aa)))  # (C4) lower
    qs.append(zN - v - sum(x << t for t, x in enumerate(ap)))  # (C4) upper
    qs.append((1 - s) * (z1 - 1 - g) + s * (g - zN - 1) - sum(x << t for t, x in enumerate(bb)))  # (C5)
    return [q % p for q in qs]


@dataclass(frozen=True)
class _Challenges:
    gamma: int
    tau: list[int]
    tau1: list[int]
    tau2: list[int]
    rho0: int
    rho2: int
    rho3: int
    rho_p: int


def _f_value(
    vals: Sequence[int], eq_t: int, eq_d: int, z: int, ch: _Challenges, ell: int, z1: int, zN: int, p: int
) -> int:
    """F at one point (eq. (4)), from the vector values there."""
    qs = _constraints(vals, ell, z1, zN, p)
    acc, gp = 0, 1
    for q in qs:
        acc = (acc + gp * q) % p
        gp = gp * ch.gamma % p
    e = vals[2 * ell]
    v = sum(x << t for t, x in enumerate(vals[ell : 2 * ell]))
    return (ch.rho0 * eq_t * acc + e + ch.rho2 * eq_d * v + ch.rho3 * e * (z - v)) % p


# --------------------------------------------------------------------------
# Proof
# --------------------------------------------------------------------------
@dataclass
class Proof:
    witness_commitment: Commitment
    mask_commitment: Commitment
    mask_sum: int
    rounds: list[list[int]]  # s_i(0..d)
    inputs_values: list[int]
    witness_values: list[int]
    mask_value: int
    inputs_opening: OpeningProof
    witness_opening: OpeningProof
    mask_opening: OpeningProof
    meta: dict[str, int] = field(default_factory=dict)

    def size_field_elements(self) -> int:
        return (
            1
            + sum(len(r) for r in self.rounds)
            + len(self.inputs_values)
            + len(self.witness_values)
            + 1
            + self.inputs_opening.size_field_elements()
            + self.witness_opening.size_field_elements()
            + self.mask_opening.size_field_elements()
        )


def _start_transcript(domain: Domain, cm_inputs: Commitment, p: int, label: bytes) -> Transcript:
    tr = Transcript(b"q2pc/Pi_QZKP/" + label, p)
    tr.append_field("domain", [domain.ell, *domain.values])
    tr.append_bytes("cm_u_v", cm_inputs.root)
    return tr


def _draw_challenges(tr: Transcript, mu: int) -> _Challenges:
    return _Challenges(
        gamma=tr.challenge("gamma"),
        tau=tr.challenges("tau", mu),
        tau1=tr.challenges("tau'", mu),
        tau2=tr.challenges("tau''", mu),
        rho0=tr.challenge("rho0"),
        rho2=tr.challenge("rho2"),
        rho3=tr.challenge("rho3"),
        rho_p=tr.challenge("rho_p"),
    )


def _mask_query(point: Sequence[int], d: int, p: int) -> list[int]:
    q = [1]
    for r in point:
        acc = 1
        for _ in range(d):
            acc = acc * r % p
            q.append(acc)
    return q


def prove(
    domain: Domain,
    committed: CommittedInputs,
    witness: Witness,
    params: ZKParams,
    rng: random.Random,
    label: bytes = b"",
    strict: bool = True,
) -> Proof:
    """Algorithm 8, prover side.

    ``strict=False`` lets a (cheating) prover run on a witness outside R_cons;
    used by the tests to check that such proofs are rejected.
    """
    p, mu, ell, d = params.p, domain.mu, domain.ell, SUMCHECK_DEGREE
    size = domain.size
    wvecs = _witness_vectors(domain, committed.v, witness, strict)
    cm_w, st_w, rands_w = _commit_vectors(wvecs, mu, params, rng)
    # Masking polynomial p(X) = p0 + sum_t p_t(X_t), deg p_t = d, p_t(0) = 0.
    p0 = rng.randrange(p)
    pc = [[rng.randrange(p) for _ in range(d)] for _ in range(mu)]  # coefficients of X^1..X^d
    mask_row = [p0] + [c for row in pc for c in row]
    cm_p, st_p = TensorPCS(params.pcs(), rng).commit([[mask_row]])
    pt1 = [sum(row) % p for row in pc]  # p_t(1)
    P = (pow(2, mu, p) * p0 + pow(2, mu - 1, p) * sum(pt1)) % p

    tr = _start_transcript(domain, committed.commitment, p, label)
    tr.append_bytes("cm_w", cm_w.root)
    tr.append_bytes("cm_p", cm_p.root)
    tr.append_field("P", P)
    ch = _draw_challenges(tr, mu)

    vectors = committed.vectors + wvecs
    rands = committed.randomizers + rands_w
    tables = [[x % p for x in vec] for vec in vectors]
    consts = [0] * len(vectors)
    eq_t = eq_table(ch.tau, p)
    eq1 = eq_table(ch.tau1, p)
    eq2 = eq_table(ch.tau2, p)
    eq_d = [(a - b) % p for a, b in zip(eq1, eq2)]
    zt = [z % p for z in domain.padded()]
    assert len(zt) == size

    rounds: list[list[int]] = []
    point: list[int] = []
    p_prefix = 0  # sum_{t < i} p_t(r_t)
    for i in range(mu):
        half = len(eq_t) // 2
        evals = []
        for X in range(d + 1):
            quad = X * (1 - X)
            total = 0
            for k in range(half):
                vals = [
                    (tab[k] + X * (tab[half + k] - tab[k]) + consts[j] + rands[j][i] * quad) % p
                    for j, tab in enumerate(tables)
                ]
                et = (eq_t[k] + X * (eq_t[half + k] - eq_t[k])) % p
                ed = (eq_d[k] + X * (eq_d[half + k] - eq_d[k])) % p
                zz = (zt[k] + X * (zt[half + k] - zt[k])) % p
                total += _f_value(vals, et, ed, zz, ch, ell, domain.z1, domain.zN, p)
            # Masking polynomial contribution.
            pi_x = sum(c * pow(X, j + 1, p) for j, c in enumerate(pc[i])) % p
            rest = mu - i - 1
            ps = pow(2, rest, p) * (p0 + p_prefix + pi_x)
            if rest >= 1:
                ps += pow(2, rest - 1, p) * sum(pt1[i + 1 :])
            evals.append((total + ch.rho_p * ps) % p)
        tr.append_field(f"sumcheck/{i}", evals)
        r = tr.challenge(f"r/{i}")
        rounds.append(evals)
        point.append(r)
        tables = [fold(tab, r, p) for tab in tables]
        consts = [(c + rands[j][i] * r * (1 - r)) % p for j, c in enumerate(consts)]
        eq_t, eq_d, zt = fold(eq_t, r, p), fold(eq_d, r, p), fold(zt, r, p)
        p_prefix = (p_prefix + sum(c * pow(r, j + 1, p) for j, c in enumerate(pc[i]))) % p

    pcs = TensorPCS(params.pcs(), rng)
    mr = mu // 2
    q_row = monomial_vector(point[:mr], 2, p)
    q_col = monomial_vector(point[mr:], 2, p)
    in_vals, in_open = pcs.open(committed.state, q_row, q_col, tr)
    w_vals, w_open = pcs.open(st_w, q_row, q_col, tr)
    (m_val,), m_open = pcs.open(st_p, [1], _mask_query(point, d, p), tr)
    return Proof(cm_w, cm_p, P, rounds, in_vals, w_vals, m_val, in_open, w_open, m_open)


def verify(
    domain: Domain,
    cm_inputs: Commitment,
    proof: Proof,
    params: ZKParams,
    label: bytes = b"",
) -> bool:
    """Algorithm 8, verifier side."""
    p, mu, ell, d = params.p, domain.mu, domain.ell, SUMCHECK_DEGREE
    if cm_inputs.num_matrices != 2 * ell or proof.witness_commitment.num_matrices != 3 + 3 * ell:
        return False
    if len(proof.rounds) != mu or any(len(r) != d + 1 for r in proof.rounds):
        return False
    tr = _start_transcript(domain, cm_inputs, p, label)
    tr.append_bytes("cm_w", proof.witness_commitment.root)
    tr.append_bytes("cm_p", proof.mask_commitment.root)
    tr.append_field("P", proof.mask_sum)
    ch = _draw_challenges(tr, mu)

    claim = (1 + ch.rho_p * proof.mask_sum) % p
    point: list[int] = []
    for i, evals in enumerate(proof.rounds):
        if (evals[0] + evals[1]) % p != claim:
            return False
        tr.append_field(f"sumcheck/{i}", evals)
        r = tr.challenge(f"r/{i}")
        claim = lagrange_eval(evals, r, p)
        point.append(r)

    pcs = TensorPCS(params.pcs())
    mr = mu // 2
    q_row = monomial_vector(point[:mr], 2, p)
    q_col = monomial_vector(point[mr:], 2, p)
    if not pcs.verify(cm_inputs, q_row, q_col, proof.inputs_values, proof.inputs_opening, tr):
        return False
    if not pcs.verify(proof.witness_commitment, q_row, q_col, proof.witness_values, proof.witness_opening, tr):
        return False
    if not pcs.verify(proof.mask_commitment, [1], _mask_query(point, d, p), [proof.mask_value], proof.mask_opening, tr):
        return False

    vals = list(proof.inputs_values) + list(proof.witness_values)
    eq_t = _eq(ch.tau, point, p)
    eq_d = (_eq(ch.tau1, point, p) - _eq(ch.tau2, point, p)) % p
    z = mle_eval(domain.padded(), point, p)
    f_r = _f_value(vals, eq_t, eq_d, z, ch, ell, domain.z1, domain.zN, p)
    return (f_r + ch.rho_p * proof.mask_value) % p == claim


def _eq(a: Sequence[int], b: Sequence[int], p: int) -> int:
    acc = 1
    for x, y in zip(a, b):
        acc = acc * (x * y + (1 - x) * (1 - y)) % p
    return acc


def knowledge_error(domain: Domain, params: ZKParams) -> float:
    """((d + 2) mu + m + 4) / |F| (Theorem 9(b), arithmetic part)."""
    m = 5 * domain.ell + 6
    return ((SUMCHECK_DEGREE + 2) * domain.mu + m + 4) / params.p
