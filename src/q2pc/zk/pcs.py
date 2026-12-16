"""A hash-based, hiding polynomial commitment with tensor-query openings.

This is a Ligero/Brakedown-style commitment (instantiation (i) of
Appendix E.4), specialised to what the argument needs:

* A committed object is a list of matrices ``M_j`` (R x C) over F_p; the
  value opened for ``M_j`` at a query ``(q_row, q_col)`` is
  ``q_row^T M_j q_col``.  A polynomial of individual degree ``D`` in ``mu``
  variables is a matrix of its monomial coefficients, with the first
  variables indexing rows; its evaluation at ``r`` is a tensor query.
* Every row (plus two random *mask rows*) is extended by ``t`` random
  coefficients and Reed-Solomon encoded at ``n = rate * (C + t)`` points.
  The columns of the encoded matrix are hashed with fresh salts into a
  Merkle tree; the root is the commitment.
* An opening reveals ``y_j`` for every matrix, a masked random combination
  of the queried rows (evaluation check), a masked random combination of all
  rows (proximity test), and ``t`` columns with Merkle paths.

Hiding/zero-knowledge: each row carries ``t`` uniformly random top
coefficients, so any ``t`` evaluations outside the message are uniform; both
revealed combinations are masked by a uniformly random committed row.
Binding/soundness rest on collision resistance (collapse-binding in the QROM)
and on the Reed-Solomon proximity test; soundness error decreases
exponentially in ``t``.  A commitment must be opened at most once.
"""

from __future__ import annotations

import random
import secrets
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

from q2pc.zk.merkle import MerkleTree, verify_path
from q2pc.zk.transcript import Transcript, field_bytes

Matrix = list[list[int]]


@dataclass(frozen=True)
class PCSParams:
    p: int
    rate: int = 4  # inverse code rate
    queries: int = 64  # opened columns = random pad coefficients per row

    def codeword_length(self, cols: int) -> int:
        return self.rate * (cols + self.queries)


@lru_cache(maxsize=32)
def _vandermonde(p: int, n: int, k: int) -> tuple[tuple[int, ...], ...]:
    """Rows (x^0, ..., x^{k-1}) for x = 1..n."""
    out = []
    for x in range(1, n + 1):
        row, acc = [], 1
        for _ in range(k):
            row.append(acc)
            acc = acc * x % p
        out.append(tuple(row))
    return tuple(out)


def rs_encode(coeffs: Sequence[int], n: int, p: int) -> list[int]:
    V = _vandermonde(p, n, len(coeffs))
    return [sum(c * v for c, v in zip(coeffs, row)) % p for row in V]


@dataclass(frozen=True)
class Commitment:
    root: bytes
    num_matrices: int
    rows: int
    cols: int


@dataclass
class _ProverState:
    params: PCSParams
    matrices: list[Matrix]
    full_rows: list[list[int]]  # every row (matrix rows, then 2 masks), length C + t
    columns: list[list[int]]
    salts: list[bytes]
    tree: MerkleTree
    opened: bool = False


@dataclass
class OpeningProof:
    y_mask: int
    combined: list[int]  # length C + t
    proximity: list[int]  # length C + t
    columns: dict[int, tuple[list[int], bytes, list[bytes]]] = field(default_factory=dict)

    def size_field_elements(self) -> int:
        return 1 + len(self.combined) + len(self.proximity) + sum(len(c[0]) for c in self.columns.values())


def _leaf(column: Sequence[int], salt: bytes, p: int) -> bytes:
    nb = field_bytes(p)
    return salt + b"".join(v.to_bytes(nb, "big") for v in column)


class TensorPCS:
    def __init__(self, params: PCSParams, rng: random.Random | None = None) -> None:
        self.params = params
        self.rng = rng or random.SystemRandom()

    # ----------------------------------------------------------------- commit
    def commit(self, matrices: Sequence[Matrix]) -> tuple[Commitment, _ProverState]:
        if not matrices:
            raise ValueError("nothing to commit")
        R, C = len(matrices[0]), len(matrices[0][0])
        if any(len(M) != R or any(len(row) != C for row in M) for M in matrices):
            raise ValueError("all matrices must have the same shape")
        p, t = self.params.p, self.params.queries
        n = self.params.codeword_length(C)
        rnd = lambda: self.rng.randrange(p)  # noqa: E731
        full_rows = [[v % p for v in row] + [rnd() for _ in range(t)] for M in matrices for row in M]
        full_rows += [[rnd() for _ in range(C + t)] for _ in range(2)]  # eval mask, proximity mask
        encoded = [rs_encode(row, n, p) for row in full_rows]
        columns = [[enc[j] for enc in encoded] for j in range(n)]
        salts = [secrets.token_bytes(32) for _ in range(n)]
        tree = MerkleTree.build([_leaf(col, s, p) for col, s in zip(columns, salts)])
        com = Commitment(tree.root, len(matrices), R, C)
        state = _ProverState(self.params, [list(map(list, M)) for M in matrices], full_rows, columns, salts, tree)
        return com, state

    # ------------------------------------------------------------------- open
    def open(
        self, state: _ProverState, q_row: Sequence[int], q_col: Sequence[int], tr: Transcript
    ) -> tuple[list[int], OpeningProof]:
        if state.opened:
            raise RuntimeError("a hiding commitment may be opened only once")
        state.opened = True
        p = self.params.p
        C = len(q_col)
        R = len(q_row)
        k = len(state.matrices)
        ys = []
        for M in state.matrices:
            rowcomb = [sum(q_row[i] * M[i][c] for i in range(R)) % p for c in range(C)]
            ys.append(sum(a * b for a, b in zip(rowcomb, q_col)) % p)
        mask_eval = state.full_rows[k * R]
        mask_prox = state.full_rows[k * R + 1]
        y_mask = sum(a * b for a, b in zip(mask_eval[:C], q_col)) % p
        tr.append_field("pcs/values", ys)
        tr.append_field("pcs/y_mask", y_mask)
        alpha = tr.challenges("pcs/alpha", k)
        beta = tr.challenge("pcs/beta")
        gamma = tr.challenges("pcs/gamma", k * R)
        width = len(mask_eval)
        combined = list(mask_eval)
        combined = [beta * v % p for v in combined]
        proximity = list(mask_prox)
        for j in range(k):
            for i in range(R):
                row = state.full_rows[j * R + i]
                ce = alpha[j] * q_row[i] % p
                cp = gamma[j * R + i]
                for c in range(width):
                    combined[c] = (combined[c] + ce * row[c]) % p
                    proximity[c] = (proximity[c] + cp * row[c]) % p
        tr.append_field("pcs/combined", combined)
        tr.append_field("pcs/proximity", proximity)
        n = len(state.columns)
        idx = tr.challenge_indices("pcs/columns", n, self.params.queries)
        proof = OpeningProof(y_mask, combined, proximity)
        for j in idx:
            proof.columns[j] = (state.columns[j], state.salts[j], state.tree.path(j))
        return ys, proof

    # ----------------------------------------------------------------- verify
    def verify(
        self,
        com: Commitment,
        q_row: Sequence[int],
        q_col: Sequence[int],
        ys: Sequence[int],
        proof: OpeningProof,
        tr: Transcript,
    ) -> bool:
        p, t = self.params.p, self.params.queries
        R, C, k = com.rows, com.cols, com.num_matrices
        if len(q_row) != R or len(q_col) != C or len(ys) != k:
            return False
        width = C + t
        if len(proof.combined) != width or len(proof.proximity) != width:
            return False
        tr.append_field("pcs/values", ys)
        tr.append_field("pcs/y_mask", proof.y_mask)
        alpha = tr.challenges("pcs/alpha", k)
        beta = tr.challenge("pcs/beta")
        gamma = tr.challenges("pcs/gamma", k * R)
        tr.append_field("pcs/combined", proof.combined)
        tr.append_field("pcs/proximity", proof.proximity)
        n = self.params.codeword_length(C)
        idx = tr.challenge_indices("pcs/columns", n, t)
        # Evaluation consistency on the message part.
        claimed = (sum(a * y for a, y in zip(alpha, ys)) + beta * proof.y_mask) % p
        if sum(a * b for a, b in zip(proof.combined[:C], q_col)) % p != claimed:
            return False
        enc_comb = rs_encode(proof.combined, n, p)
        enc_prox = rs_encode(proof.proximity, n, p)
        if set(proof.columns) != set(idx):
            return False
        for j in idx:
            col, salt, path = proof.columns[j]
            if len(col) != k * R + 2:
                return False
            if not verify_path(com.root, j, _leaf(col, salt, p), path):
                return False
            ce = beta * col[k * R]
            cp = col[k * R + 1]
            for jj in range(k):
                for i in range(R):
                    ce += alpha[jj] * q_row[i] * col[jj * R + i]
                    cp += gamma[jj * R + i] * col[jj * R + i]
            if ce % p != enc_comb[j] or cp % p != enc_prox[j]:
                return False
        return True
