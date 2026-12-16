"""A binary Merkle tree with SHA3-256 (leaves are salted by the caller)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


def _h(tag: bytes, *parts: bytes) -> bytes:
    h = hashlib.sha3_256(tag)
    for p in parts:
        h.update(p)
    return h.digest()


def leaf_hash(data: bytes) -> bytes:
    return _h(b"\x00leaf", data)


@dataclass
class MerkleTree:
    levels: list[list[bytes]]

    @classmethod
    def build(cls, leaves: list[bytes]) -> MerkleTree:
        if not leaves:
            raise ValueError("empty tree")
        level = [leaf_hash(x) for x in leaves]
        levels = [level]
        while len(level) > 1:
            if len(level) % 2:
                level = level + [level[-1]]
            level = [_h(b"\x01node", level[i], level[i + 1]) for i in range(0, len(level), 2)]
            levels.append(level)
        return cls(levels)

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

    def path(self, index: int) -> list[bytes]:
        out = []
        for level in self.levels[:-1]:
            sib = index ^ 1
            out.append(level[sib] if sib < len(level) else level[index])
            index >>= 1
        return out


def verify_path(root: bytes, index: int, leaf: bytes, path: list[bytes]) -> bool:
    node = leaf_hash(leaf)
    for sib in path:
        node = _h(b"\x01node", sib, node) if index & 1 else _h(b"\x01node", node, sib)
        index >>= 1
    return node == root
