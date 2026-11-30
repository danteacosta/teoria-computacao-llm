"""Behavioral unit tests for the formal Deterministic Finite Automaton and protocol."""

import unittest

from automato_llm.dfa import AutomatonDefinitionError, DeterministicFiniteAutomaton
from automato_llm.protocol import (
    PROTOCOL_ALPHABET,
    PROTOCOL_NAME,
    STATE_ACCEPTED,
    STATE_HAS_DECISION,
    STATE_HAS_EVIDENCE,
    STATE_HAS_INTENT,
    STATE_HAS_RISK,
    STATE_REJECTED,
    STATE_START,
    build_diagnostic_protocol_dfa,
    render_dfa_mermaid,
)


class DeterministicFiniteAutomatonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dfa = build_diagnostic_protocol_dfa()

    def test_diagnostic_protocol_satisfies_all_formal_dfa_invariants(self) -> None:
        invariants = self.dfa.verify_invariants()

        self.assertEqual(self.dfa.name, PROTOCOL_NAME)
        self.assertTrue(invariants["initial_state_in_states"])
        self.assertTrue(invariants["accept_states_subset_of_states"])
        self.assertTrue(invariants["trap_state_in_states"])
        self.assertTrue(invariants["transition_function_is_total"])
        self.assertTrue(invariants["trap_state_is_absorbing"])
        self.assertTrue(invariants["accept_states_reachable_from_initial"])

    def test_rejects_incomplete_transition_table_during_construction(self) -> None:
        with self.assertRaises(AutomatonDefinitionError):
            DeterministicFiniteAutomaton(
                name="BROKEN_DFA",
                states=frozenset({"S0", "ERR"}),
                alphabet=frozenset({"A", "B"}),
                transitions={("S0", "A"): "S0"},
                initial_state="S0",
                accept_states=frozenset({"S0"}),
                trap_state="ERR",
            )

    def test_accepts_minimal_valid_sequence_without_optional_risk_and_records_full_trace(self) -> None:
        run = self.dfa.run(["INTENT", "EVIDENCE", "DECISION", "CONFIDENCE"])

        self.assertTrue(run.accepted)
        self.assertEqual(run.final_state, STATE_ACCEPTED)
        self.assertEqual(run.failure_kind, None)
        self.assertEqual(len(run.trace), 4)
        self.assertEqual(run.trace[0].from_state, STATE_START)
        self.assertEqual(run.trace[0].symbol, "INTENT")
        self.assertEqual(run.trace[0].to_state, STATE_HAS_INTENT)
        self.assertTrue(run.trace[0].accepted_transition)
        self.assertEqual(run.trace[3].to_state, STATE_ACCEPTED)

    def test_accepts_multiple_evidences_and_multiple_risks(self) -> None:
        sequence = [
            "INTENT",
            "EVIDENCE",
            "EVIDENCE",
            "RISK",
            "RISK",
            "DECISION",
            "CONFIDENCE",
        ]

        run = self.dfa.run(sequence)

        self.assertTrue(run.accepted)
        self.assertEqual(run.final_state, STATE_ACCEPTED)
        self.assertEqual(run.trace[2].from_state, STATE_HAS_EVIDENCE)
        self.assertEqual(run.trace[2].to_state, STATE_HAS_EVIDENCE)
        self.assertEqual(run.trace[4].from_state, STATE_HAS_RISK)
        self.assertEqual(run.trace[4].to_state, STATE_HAS_RISK)

    def test_rejects_empty_sequence_with_expected_initial_symbols(self) -> None:
        run = self.dfa.run([])

        self.assertFalse(run.accepted)
        self.assertEqual(run.final_state, STATE_START)
        self.assertEqual(run.failure_kind, "EMPTY_SEQUENCE")
        self.assertEqual(run.expected_symbols, ("INTENT",))

    def test_rejects_incomplete_sequence_before_confidence_without_entering_trap(self) -> None:
        run = self.dfa.run(["INTENT", "EVIDENCE", "DECISION"])

        self.assertFalse(run.accepted)
        self.assertEqual(run.final_state, STATE_HAS_DECISION)
        self.assertEqual(run.failure_kind, "INCOMPLETE_SEQUENCE")
        self.assertEqual(run.expected_symbols, ("CONFIDENCE",))

    def test_rejects_skipped_evidence_and_stays_absorbed_in_trap_state(self) -> None:
        run = self.dfa.run(["INTENT", "DECISION", "CONFIDENCE"])

        self.assertFalse(run.accepted)
        self.assertEqual(run.final_state, STATE_REJECTED)
        self.assertEqual(run.failure_kind, "INVALID_TRANSITION")
        self.assertEqual(run.failure_step_index, 1)
        self.assertEqual(run.expected_symbols, ("EVIDENCE",))
        self.assertFalse(run.trace[1].accepted_transition)
        self.assertEqual(run.trace[2].from_state, STATE_REJECTED)
        self.assertEqual(run.trace[2].to_state, STATE_REJECTED)

    def test_rejects_trailing_symbol_after_reaching_accepted_state(self) -> None:
        run = self.dfa.run(["INTENT", "EVIDENCE", "DECISION", "CONFIDENCE", "DECISION"])

        self.assertFalse(run.accepted)
        self.assertEqual(run.final_state, STATE_REJECTED)
        self.assertEqual(run.failure_kind, "INVALID_TRANSITION")
        self.assertEqual(run.failure_step_index, 4)
        self.assertEqual(run.expected_symbols, ())

    def test_rejects_symbol_outside_alphabet_as_protocol_error(self) -> None:
        with self.assertRaises(ValueError):
            self.dfa.run(["INTENT", "NOT_IN_SIGMA"])

    def test_repeated_runs_on_same_dfa_are_idempotent_and_stateless(self) -> None:
        first = self.dfa.run(["INTENT", "DECISION"])
        second = self.dfa.run(["INTENT", "EVIDENCE", "DECISION", "CONFIDENCE"])

        self.assertFalse(first.accepted)
        self.assertTrue(second.accepted)
        self.assertEqual(self.dfa.alphabet, PROTOCOL_ALPHABET)

    def test_renders_mermaid_state_diagram_containing_states_and_transitions(self) -> None:
        diagram = render_dfa_mermaid(self.dfa)

        self.assertIn("stateDiagram-v2", diagram)
        self.assertIn(f"[*] --> {STATE_START}", diagram)
        self.assertIn(f"{STATE_ACCEPTED} --> [*]", diagram)
        self.assertIn("INTENT", diagram)
        self.assertIn("EVIDENCE", diagram)


if __name__ == "__main__":
    unittest.main()
