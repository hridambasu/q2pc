# Paper-to-code map

Every numbered statement of the paper, where it lives in the code, and the test that checks it.
The third column also lists the Lean 4 declaration names from Appendix F (Table 1) of the paper, so the executable checks can be read side by side with the mechanized ones.

| Paper item | Code | Test | Lean (Appendix F) |
|---|---|---|---|
| Bell states `|g_{u,v}⟩`, `P_s = X^u Z^v` | `quantum/bell.py` | `test_quantum.py::test_bell_basis_is_orthonormal` | |
| Lemma 1 (Pauli action) | `analysis/quantum_checks.pauli_action_error` | `test_quantum.py::test_lemma1_pauli_action` | `Auth.malleable` |
| Proposition 1 (unauthenticated shares are insecure) | `quantum/bell.apply_pauli` | `test_quantum.py::test_proposition1_unauthenticated_shares_are_insecure` | `Auth.z_flips_output`, `pauli_attack_prob_one` |
| Lemma 2 (Bell twirl), any L, any ancilla | `analysis/quantum_checks.twirl_deviation` | `test_quantum.py::test_lemma2_bell_twirl` | `Auth.twirl` (L = 1) |
| AMD code, `Enc(x; r)` | `crypto/amd.AMDCode` | `test_crypto.py::test_encode_and_validate` | |
| Lemma 3 (AMD bound) | `crypto/amd.AMDCode.accepting_randomness` | `test_crypto.py::test_lemma3_amd_bound_exhaustive`, `test_lemma3_bound_is_tight_for_some_error`, `test_char_two_three_ne_zero` | `amd_bad_keys_le`, `badPoly_eval`, `char_two_three_ne_zero` |
| ι, F₂-linear bijection | `crypto/amd.AMDCode.iota` | `test_crypto.py::test_iota_is_linear_bijection` | |
| Bell-AMD Gen / Release / Verify | `quantum/transport.gen`, `verify` | `test_quantum.py::test_bell_amd_honest_round_trip` | |
| Lemma 4(a) hiding | | `test_quantum.py::test_lemma4a_hiding` | |
| Lemma 4(b) simulatable verification | | `test_quantum.py::test_lemma4b_forgery_rate_matches_amd_bound` | |
| Lemma 4(c) deferred encoding | | `test_quantum.py::test_lemma4c_deferred_encoding` | |
| Fresh-qubit illustration (App. B.1) | `analysis/quantum_checks.fresh_qubit_distribution` | `test_quantum.py::test_fresh_qubit_gives_uniform_outcomes` | `fresh_qubit_uniform` |
| Algorithm 1 (QShareGen) | `protocols/hybrid.BellAMDTransport.share_gen` with `LockedGT.dealer` | `test_hybrid.py::test_correct_no_abort` | |
| Algorithm 2 (Π^QMP_Fair) and its defaults | `protocols/hybrid.BellAMDTransport.run`, `LockedGT.default` | `test_hybrid.py::test_defaults_after_abort_match_algorithm_2` | `correct_no_abort` |
| Theorems 1, 2 (forgery) | `BellAMDTransport.forgery_bound` | `test_hybrid.py::test_theorems_1_2_forgeries_detected`, `test_forgery_rate_small_field`, `test_swap_attack_detected` | |
| Locked-message protocols | `protocols/locked.py` | | |
| Lemma 5 (transport) | `BellAMDTransport` vs `run_locked` | `test_hybrid.py::test_lemma5_transport_matches_locked_protocol` | |
| Proposition 2 (Π^lock_GT, error 0) | `analysis/simulators.simulate_gt`, `analysis/fairness.check_gt_fairness` | `test_fairness.py::test_proposition2_exhaustive`, `test_simulator_query_is_online_and_input_independent` | `fair_corruptP1`, `fair_corruptP2`, `simInput1_online`, `simInput2_online` |
| Remark 1 (naive default) | `analysis/fairness.naive_default_counterexample` | `test_fairness.py::test_remark1_naive_default_not_simulatable` | `naive_default_not_simulatable` |
| Remark 2 (simulator input) | `analysis/simulators.TrustedParty` holds the honest input | `test_fairness.py::test_simulator_query_is_online_and_input_independent` | |
| Theorem 3 | Lemma 5 + Proposition 2 | the two rows above | |
| Theorem 4 (sequential composition) | the real-world protocols call G sequentially | `test_real.py` | `composition`, `composition_perfect` |
| Algorithm 3 (share generation, per-round inputs) | `protocols/real.honest_round_inputs`, `RealMillionaires.run` | `test_real.py::test_real_millionaires_correct` | |
| Algorithm 4 (reconstruction) | `RealMillionaires.run` | `test_real.py::test_real_abort_defaults`, `test_superdense_forgery_detected` | `p1_garbage_check`, `p2_garbage_check` (`test_zk.py::test_garbage_checks`) |
| Theorem 5 (need for C6) | `protocols/real.EarlyPlacementAdversary` | `test_real.py::test_inconsistent_inputs_rejected_by_zk` | |
| Lemma 6 (superdense transport) | `quantum/transport.superdense_*` | `test_quantum.py::test_superdense_*` | |
| Algorithm 5 (QEShareGen) | `LockedXor.dealer` + `BellAMDTransport` | `test_hybrid.py::test_embedded_xor_*` | |
| Algorithm 6 (Π^QEP_Fair) | `BellAMDTransport.run` with `LockedXor` | `test_hybrid.py::test_embedded_xor_abort_outputs_previous_value` | |
| Theorem 7 | same transport | `test_hybrid.py::test_embedded_xor_forgery_detected` | |
| Theorem 8 / App. B.5 (GHKL simulators) | `analysis/simulators.simulate_xor`, `analysis/fairness.xor_*_distribution` | `test_fairness.py::test_theorem8_exact_bound` | not mechanized in the paper |
| GHKL linear system, γ ≤ 1/5 | `analysis/ghkl.py` | `test_fairness.py::test_ghkl_system_threshold` | not mechanized in the paper |
| Remark 5 / App. D (OR construction leaks) | `protocols/functions.or_construction_leaks_order` | `test_fairness.py::test_remark5_or_construction_leaks_order` | `xorFn_eq_or`, `or_construction_leaks_order` |
| Eq. (3) comparison circuit | `mpc/gadgets.greater_than` | `test_mpc.py::test_gt_circuit_iff` | `gtCircuit_iff` |
| App. C.2 AND gadgets | `mpc/gmw.and_gadget_*` | `test_mpc.py::test_and_gadget_*`, `test_and_masked_hides` | `and_gadget_correct`, `and_gadget_leaks`, `and_masked_correct`, `and_masked_hides` |
| App. C.3 F_cGF | `mpc/functionalities.ComparisonShareGen` | `test_mpc.py::test_comparison_share_gen` | |
| App. D ShareGen_⊕ (bias-1/5 coin by rejection) | `mpc/functionalities.XorShareGen` | `test_mpc.py::test_xor_share_gen`, `test_xor_share_gen_coin_bias` | |
| App. A.8 Crépeau OT | `ot/crepeau.CrepeauOT` | `test_mpc.py::test_crepeau_*`, `test_gmw_over_quantum_ot` | |
| Definition 3 (R_cons) and its consequence | `zk/qzkp.check_relation`, `rcons_consequence` | `test_zk.py::test_completeness` | `Rcons`, `Rcons_consequence` |
| App. E.2 arithmetization, integer lifting | `zk/qzkp._constraints` | `test_zk.py::test_lift_eq_field_is_large_enough` | `lift_eq` |
| Zero-check, Lemma 7 (constancy), eq. (4) | `zk/qzkp.prove` / `verify` | `test_zk.py::test_reject_*` | `zero_check_sound` |
| App. E.3 randomized extensions, masked sumcheck | `zk/poly.monomial_coefficients`, `zk/qzkp.prove` | `test_zk.py::test_monomial_coefficients_match_randomized_extension` | |
| App. E.4 polynomial commitment, instantiation (i) | `zk/pcs.TensorPCS` | `test_zk.py::test_pcs_open_verify_and_tamper` | |
| Algorithm 8 (Π_QZKP) | `zk/qzkp.prove`, `zk/qzkp.verify` | `test_zk.py` | |
| Theorem 9(b) knowledge error | `zk/qzkp.knowledge_error` | `test_zk.py::test_knowledge_error_is_negligible` | `knowledge_error_arith` |
| App. D real-world π_⊕ | `protocols/real.RealEmbeddedXor` | `test_real.py::test_real_embedded_xor` | |
