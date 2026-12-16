"""Bell states and the authenticated Bell encoding (Lemmas 1, 2, 4; Proposition 1)."""

import random

import numpy as np
import pytest

from q2pc.analysis.quantum_checks import (
    fresh_qubit_distribution,
    pauli_action_error,
    random_kraus,
    twirl_deviation,
)
from q2pc.crypto.amd import AMDCode
from q2pc.crypto.gf2k import GF2k
from q2pc.quantum.bell import (
    BELL_INDICES,
    apply_pauli,
    bell_measure,
    bell_vector,
    pauli,
    prepare_bell,
    prepare_epr_string,
)
from q2pc.quantum.simulator import QuantumSystem
from q2pc.quantum.transport import (
    BOT,
    REJECT,
    MessageAlphabet,
    gen,
    superdense_prepare,
    superdense_receive,
    superdense_release,
    verify,
)


@pytest.fixture
def system():
    return QuantumSystem(np.random.default_rng(1))


def test_bell_basis_is_orthonormal():
    B = np.stack([bell_vector(s) for s in BELL_INDICES], axis=1)
    assert np.allclose(B.conj().T @ B, np.eye(4))


def test_lemma1_pauli_action():
    """Auth.malleable: (P_t (x) I)|g_s> = +-|g_{s+t}>."""
    assert pauli_action_error() < 1e-12


def test_bell_measurement_is_deterministic_on_bell_states(system):
    for s in BELL_INDICES:
        a, b = prepare_bell(system, s)
        assert bell_measure(system, a, b) == s


def test_proposition1_unauthenticated_shares_are_insecure(system):
    """Auth.z_flips_output: Z on one half turns an encoding of 0 into one of 1."""
    a, b = prepare_bell(system, (0, 0))  # bit 0 encoded as |g_{0,0}>
    apply_pauli(system, a, (0, 1))
    assert bell_measure(system, a, b) == (0, 1)  # a valid encoding of the bit 1


def test_fresh_qubit_gives_uniform_outcomes():
    """fresh_qubit_uniform."""
    for s in BELL_INDICES:
        assert np.allclose(fresh_qubit_distribution(s), [0.25] * 4)


@pytest.mark.parametrize("L,dW,dWo,n_ops", [(1, 1, 1, 1), (1, 2, 2, 3), (1, 2, 4, 2), (2, 2, 2, 2), (3, 1, 2, 1)])
def test_lemma2_bell_twirl(L, dW, dWo, n_ops):
    """Auth.twirl: (error, side register) is independent of the encoded index."""
    rng = np.random.default_rng(L * 100 + dW * 10 + dWo)
    kraus = random_kraus(2**L * dW, 2**L * dWo, n_ops, rng)
    omega = rng.normal(size=dW) + 1j * rng.normal(size=dW)
    omega /= np.linalg.norm(omega)
    assert twirl_deviation(L, kraus, omega, dWo) < 1e-10


def test_simulator_merges_and_splits(system):
    pairs = prepare_epr_string(system, 3)
    a0, a1 = pairs[0][0], pairs[1][0]
    cnot = np.eye(4)[[0, 1, 3, 2]]
    system.apply(cnot, [a0, a1])  # entangle two pairs
    rho = system.reduced([a0])
    assert np.allclose(rho, np.eye(2) / 2)
    bell_measure(system, *pairs[0])
    bell_measure(system, *pairs[1])
    assert len(system._groups) <= 4


# ----------------------------------------------------------- Bell-AMD
@pytest.fixture
def alphabet():
    return MessageAlphabet.standard(AMDCode(GF2k(4), 1), [0, 1, BOT])


def test_bell_amd_honest_round_trip(system, alphabet):
    for m in (0, 1, BOT):
        sh = gen(system, alphabet, m)
        assert verify(system, alphabet, sh.sender_halves, sh.receiver_halves) == m


def test_lemma4a_hiding(system, alphabet):
    """Reduced states of A and of B are maximally mixed, whatever m and r."""
    for m in (0, 1):
        sh = gen(system, alphabet, m, r=5)
        for q in sh.sender_halves + sh.receiver_halves:
            assert np.allclose(system.reduced([q]), np.eye(2) / 2)


def test_lemma4c_deferred_encoding(system, alphabet):
    """Preparing |g_c> equals preparing |Phi+>^L and applying P_c to A later."""
    c = alphabet.codeword_indices(1, 9)
    sh = gen(system, alphabet, 1, r=9)
    pairs = prepare_epr_string(system, len(c))
    for (a, _), s in zip(pairs, c):
        apply_pauli(system, a, s)
    for k in range(len(c)):
        direct = system.reduced([sh.sender_halves[k], sh.receiver_halves[k]])
        deferred = system.reduced(list(pairs[k]))
        assert np.allclose(direct, deferred)


def test_lemma4b_forgery_rate_matches_amd_bound(alphabet):
    """Pauli attacks are accepted exactly when r is an accepting key (<= (d+1)/q)."""
    code = alphabet.code
    rng = random.Random(3)
    sysq = QuantumSystem(np.random.default_rng(3))
    trials = 1200
    accepted_wrong = 0
    # Error that flips the label X_0 = 0 to X_1 = 1 (bit 0 of x_1): accepted iff r = 0 (1/16).
    for _ in range(trials):
        sh = gen(sysq, alphabet, 0, rng=rng)
        apply_pauli(sysq, sh.sender_halves[0], (1, 0))
        v = verify(sysq, alphabet, sh.sender_halves, sh.receiver_halves)
        if v is not REJECT and v != 0:
            accepted_wrong += 1
    rate = accepted_wrong / trials
    assert len(code.accepting_randomness((0,), (1, 0, 0))) == 1
    assert rate <= code.forgery_bound + 0.04
    assert 0.02 < rate < 0.12  # close to the exact 1/16


def test_superdense_transport_round_trip(system, alphabet):
    c = alphabet.codeword_indices(BOT, 11)
    sigma_s = [(1, 0), (0, 1), (1, 1), (0, 0), (1, 0), (0, 1)]
    sigma_r = [(u ^ a, v ^ b) for (u, v), (a, b) in zip(c, sigma_s)]
    slot = superdense_prepare(system, sigma_r)
    returned = superdense_release(system, slot.a_halves, sigma_s)
    assert superdense_receive(system, alphabet, slot, returned) is BOT


def test_superdense_tampering_detected(system):
    alph = MessageAlphabet.standard(AMDCode(GF2k(16), 1), [0, 1])
    c = alph.codeword_indices(1, 4242)
    sigma_s = [(0, 0)] * len(c)
    slot = superdense_prepare(system, c)
    returned = superdense_release(system, slot.a_halves, sigma_s)
    system.apply(pauli((0, 1)), [returned[5]])
    assert superdense_receive(system, alph, slot, returned) is REJECT
