"""q2pc: complete fairness in secure two-party computation from quantum one-wayness.

A reference implementation of the protocols of Maitra, Paul, Pal, Samanta and
Basu, "Complete Fairness in Secure Two-Party Computation from Quantum
One-Wayness".

Layers
------
``q2pc.crypto``     GF(2^kappa) and the keyless AMD code with the map iota.
``q2pc.quantum``    Exact simulator, Bell states, Bell-AMD and superdense transport.
``q2pc.protocols``  Locked-message protocols, the hybrid-model protocols
                    Pi^QMP_Fair and Pi^QEP_Fair, and the real-world protocols.
``q2pc.analysis``   Ideal-world simulators and exact fairness verification.
``q2pc.mpc``        Boolean circuits and GMW with masked AND gadgets over OT.
``q2pc.ot``         Ideal OT and Crepeau's quantum OT from commitments.
``q2pc.zk``         Hash-based polynomial commitment and the argument Pi_QZKP.
"""

from q2pc.protocols.hybrid import embedded_xor_hybrid, millionaires_hybrid
from q2pc.protocols.real import RealEmbeddedXor, RealMillionaires, RealParams

__all__ = [
    "millionaires_hybrid",
    "embedded_xor_hybrid",
    "RealMillionaires",
    "RealEmbeddedXor",
    "RealParams",
]

__version__ = "0.1.0"
