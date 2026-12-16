"""Locked-message protocols (Section 2.3.2).

A *locked-message dealer* D is a randomized functionality that, on inputs
(x, y), either returns bottom to both parties or samples one message per slot.
The parties learn nothing at that point.  In slot ``(1, l)`` P2 decides
whether to release ``m^(1)_l`` (which D then reveals to P1); in slot ``(2, l)``
P1 decides whether to release ``m^(2)_l``.  If a slot is not released its
receiver halts with a *default value* that depends only on its input, its
coins, the round and the messages revealed so far.

The quantum protocols of the paper are transports of these classical
protocols (Lemma 5, Lemma 6): every adversary against the quantum protocol is
turned into one against the locked-message protocol, up to N(d+1)/q.  This
module implements the two locked-message protocols of the paper:

* :class:`LockedGT` -- the protocol Pi^lock_GT for the millionaires' problem
  (messages of Algorithm 1, defaults of Algorithm 2);
* :class:`LockedXor` -- Pi^lock_XOR for the GHKL function with an embedded
  XOR (messages of Algorithm 5, defaults of Algorithm 6).
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from q2pc.protocols.adversary import Adversary, Slot
from q2pc.protocols.functions import XOR_X, XOR_Y, f_gt, f_xor
from q2pc.quantum.transport import BOT

_SYSRAND = random.SystemRandom()


def slots(N: int) -> Iterator[Slot]:
    """Slots in protocol order: (1, 1), (2, 1), (1, 2), (2, 2), ..."""
    for ell in range(1, N + 1):
        yield (1, ell)
        yield (2, ell)


@dataclass
class HonestState:
    """What an honest party P_w knows: its input, coins and revealed messages."""

    w: int
    own_input: Any
    coins: dict[str, Any] = field(default_factory=dict)
    revealed: dict[int, Any] = field(default_factory=dict)  # round -> message
    out: Any = None


class LockedProtocol(ABC):
    """A locked-message protocol: dealer, slot validity, defaults, outputs."""

    #: Public message alphabet.
    alphabet: tuple[Any, ...]
    N: int

    @abstractmethod
    def valid_input(self, w: int, value: Any) -> bool: ...

    @abstractmethod
    def dealer(self, x: Any, y: Any, rng: random.Random) -> tuple[dict[Slot, Any], dict[str, Any]]:
        """Messages for every slot, and private dealer coins (for analysis only).

        The caller has already checked the inputs.
        """

    @abstractmethod
    def init_state(self, w: int, own_input: Any, rng: random.Random) -> HonestState: ...

    @abstractmethod
    def allowed(self, state: HonestState, ell: int, message: Any) -> bool:
        """Whether ``message`` is a value the protocol allows in slot (w, ell)."""

    @abstractmethod
    def record(self, state: HonestState, ell: int, message: Any) -> None:
        """Update the receiver's state with an accepted message."""

    @abstractmethod
    def default(self, state: HonestState, ell: int) -> Any:
        """def_w(ell): output when slot (w, ell) is not released."""

    @abstractmethod
    def dealer_abort_output(self, state: HonestState) -> Any: ...

    @abstractmethod
    def final_output(self, state: HonestState) -> Any: ...

    @abstractmethod
    def ideal(self, x: Any, y: Any) -> Any:
        """The function value f(x, y) both parties should learn."""


# --------------------------------------------------------------------------
# Pi^lock_GT
# --------------------------------------------------------------------------
class LockedGT(LockedProtocol):
    """Millionaires' problem.  P1 holds an index i, P2 an index j, in [1, N]."""

    alphabet = (0, 1, BOT)

    def __init__(self, N: int) -> None:
        if N < 1:
            raise ValueError("N must be positive")
        self.N = N

    def valid_input(self, w: int, value: Any) -> bool:
        return isinstance(value, int) and 1 <= value <= self.N

    def dealer(self, x: Any, y: Any, rng: random.Random) -> tuple[dict[Slot, Any], dict[str, Any]]:
        b = f_gt(x, y)
        msgs: dict[Slot, Any] = {}
        for ell in range(1, self.N + 1):
            msgs[(1, ell)] = b if ell == x else BOT
            msgs[(2, ell)] = b if ell == y else BOT
        return msgs, {}

    def init_state(self, w: int, own_input: Any, rng: random.Random) -> HonestState:
        return HonestState(w, own_input)

    def allowed(self, state: HonestState, ell: int, message: Any) -> bool:
        if ell == state.own_input:
            return message in (0, 1)
        return message is BOT

    def record(self, state: HonestState, ell: int, message: Any) -> None:
        state.revealed[ell] = message
        if ell == state.own_input:
            state.out = message

    def default(self, state: HonestState, ell: int) -> Any:
        own = state.own_input
        if state.w == 1:
            # def_1(l) = out_1 if l > i, else f_GT(x_i, y_max(l-1, 1)).
            return state.out if ell > own else f_gt(own, max(ell - 1, 1))
        # def_2(l) = out_2 if l > j, else 0.
        return state.out if ell > own else 0

    def dealer_abort_output(self, state: HonestState) -> Any:
        return f_gt(state.own_input, 1) if state.w == 1 else 0

    def final_output(self, state: HonestState) -> Any:
        return state.out

    def ideal(self, x: Any, y: Any) -> Any:
        return f_gt(x, y)


# --------------------------------------------------------------------------
# Pi^lock_XOR
# --------------------------------------------------------------------------
def sample_geometric(gamma: float, rng: random.Random) -> int:
    """Number of independent gamma-biased coin flips up to the first success."""
    r = 1
    while rng.random() >= gamma:
        r += 1
    return r


class LockedXor(LockedProtocol):
    """GHKL function with an embedded XOR: x in {0,1,2}, y in {0,1}.

    The dealer samples the revelation round r ~ Geom(gamma).  Before r, P1's
    message is f(x, y_hat_l) and P2's is f(x_hat_l, y) for fresh dummies;
    from r on both equal f(x, y).  A party whose slot is not released outputs
    the last value it received (its self-chosen round-0 value if none).
    """

    alphabet = (0, 1)

    def __init__(self, N: int, gamma: float = 0.2) -> None:
        if not 0 < gamma < 1:
            raise ValueError("gamma must lie in (0, 1)")
        self.N = N
        self.gamma = gamma

    def valid_input(self, w: int, value: Any) -> bool:
        return value in (XOR_X if w == 1 else XOR_Y)

    def dealer(self, x: Any, y: Any, rng: random.Random) -> tuple[dict[Slot, Any], dict[str, Any]]:
        r = sample_geometric(self.gamma, rng)
        msgs: dict[Slot, Any] = {}
        for ell in range(1, self.N + 1):
            if ell < r:
                msgs[(1, ell)] = f_xor(x, rng.choice(XOR_Y))
                msgs[(2, ell)] = f_xor(rng.choice(XOR_X), y)
            else:
                msgs[(1, ell)] = msgs[(2, ell)] = f_xor(x, y)
        return msgs, {"r": r}

    def init_state(self, w: int, own_input: Any, rng: random.Random) -> HonestState:
        st = HonestState(w, own_input)
        if w == 1:
            st.out = f_xor(own_input, rng.choice(XOR_Y))
        else:
            st.out = f_xor(rng.choice(XOR_X), own_input)
        st.coins["round0"] = st.out
        return st

    def allowed(self, state: HonestState, ell: int, message: Any) -> bool:
        return message in (0, 1)

    def record(self, state: HonestState, ell: int, message: Any) -> None:
        state.revealed[ell] = message
        state.out = message

    def default(self, state: HonestState, ell: int) -> Any:
        return state.out  # c_{l-1}

    def dealer_abort_output(self, state: HonestState) -> Any:
        return state.coins["round0"]

    def final_output(self, state: HonestState) -> Any:
        return state.out

    def ideal(self, x: Any, y: Any) -> Any:
        return f_xor(x, y)


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
@dataclass
class RunResult:
    """Outputs of one execution."""

    out1: Any
    out2: Any
    halted: Slot | None = None  # slot at which the honest party halted, if any
    forgery: bool = False  # the honest party reported a forgery
    dealer_aborted: bool = False
    adversary_output: Any = None
    meta: dict[str, Any] = field(default_factory=dict)

    def honest_output(self, corrupted: int | None) -> Any:
        if corrupted == 1:
            return self.out2
        if corrupted == 2:
            return self.out1
        return (self.out1, self.out2)


def run_locked(
    proto: LockedProtocol,
    x: Any,
    y: Any,
    adversary: Adversary | None = None,
    corrupted: int | None = None,
    rng: random.Random | None = None,
) -> RunResult:
    """Execute a locked-message protocol with at most one corrupted party."""
    rng = rng or _SYSRAND
    if (adversary is None) != (corrupted is None):
        raise ValueError("give both adversary and corrupted, or neither")
    if adversary is not None:
        adversary.party = corrupted

    inputs = {1: x, 2: y}
    honest = {w: proto.init_state(w, inputs[w], rng) for w in (1, 2) if w != corrupted}

    submitted = dict(inputs)
    if adversary is not None:
        assert corrupted is not None
        submitted[corrupted] = adversary.submit(inputs[corrupted])
    dealer_abort = (adversary is not None and adversary.abort_share_generation()) or not all(
        proto.valid_input(w, submitted[w]) for w in (1, 2)
    )
    if dealer_abort:
        outs = {w: proto.dealer_abort_output(st) for w, st in honest.items()}
        return _finish(outs, adversary, corrupted, dealer_aborted=True)

    msgs, coins = proto.dealer(submitted[1], submitted[2], rng)
    for w_recv, ell in slots(proto.N):
        sender = 3 - w_recv
        m = msgs[(w_recv, ell)]
        if sender == corrupted:
            assert adversary is not None
            if adversary.withhold((w_recv, ell)):
                st = honest[w_recv]
                outs = {w_recv: proto.default(st, ell)}
                return _finish(outs, adversary, corrupted, halted=(w_recv, ell), meta=coins)
            proto.record(honest[w_recv], ell, m)
        elif w_recv == corrupted:
            assert adversary is not None
            adversary.observe((w_recv, ell), m)
        else:
            proto.record(honest[w_recv], ell, m)
    outs = {w: proto.final_output(st) for w, st in honest.items()}
    return _finish(outs, adversary, corrupted, meta={"messages": msgs, **coins})


def _finish(
    outs: dict[int, Any],
    adversary: Adversary | None,
    corrupted: int | None,
    **kw: Any,
) -> RunResult:
    adv_out = adversary.output() if adversary is not None else None
    if corrupted is not None:
        outs[corrupted] = adv_out
    return RunResult(outs.get(1), outs.get(2), adversary_output=adv_out, **kw)
