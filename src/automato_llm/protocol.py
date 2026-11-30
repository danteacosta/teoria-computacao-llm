"""Concrete diagnostic response protocol modeled as a total DFA."""

from __future__ import annotations

from automato_llm.dfa import DeterministicFiniteAutomaton

PROTOCOL_NAME = "PROTOCOLO_DIAGNOSTICO_V1"
PROTOCOL_REGEX = "INTENT · EVIDENCE+ · RISK* · DECISION · CONFIDENCE"

SYMBOL_INTENT = "INTENT"
SYMBOL_EVIDENCE = "EVIDENCE"
SYMBOL_RISK = "RISK"
SYMBOL_DECISION = "DECISION"
SYMBOL_CONFIDENCE = "CONFIDENCE"
SYMBOL_INVALID = "INVALID"

PROTOCOL_ALPHABET: frozenset[str] = frozenset(
    {
        SYMBOL_INTENT,
        SYMBOL_EVIDENCE,
        SYMBOL_RISK,
        SYMBOL_DECISION,
        SYMBOL_CONFIDENCE,
        SYMBOL_INVALID,
    }
)

STATE_START = "START"
STATE_HAS_INTENT = "HAS_INTENT"
STATE_HAS_EVIDENCE = "HAS_EVIDENCE"
STATE_HAS_RISK = "HAS_RISK"
STATE_HAS_DECISION = "HAS_DECISION"
STATE_ACCEPTED = "ACCEPTED"
STATE_REJECTED = "REJECTED"

PROTOCOL_STATES: frozenset[str] = frozenset(
    {
        STATE_START,
        STATE_HAS_INTENT,
        STATE_HAS_EVIDENCE,
        STATE_HAS_RISK,
        STATE_HAS_DECISION,
        STATE_ACCEPTED,
        STATE_REJECTED,
    }
)

_VALID_TRANSITIONS: dict[tuple[str, str], str] = {
    (STATE_START, SYMBOL_INTENT): STATE_HAS_INTENT,
    (STATE_HAS_INTENT, SYMBOL_EVIDENCE): STATE_HAS_EVIDENCE,
    (STATE_HAS_EVIDENCE, SYMBOL_EVIDENCE): STATE_HAS_EVIDENCE,
    (STATE_HAS_EVIDENCE, SYMBOL_RISK): STATE_HAS_RISK,
    (STATE_HAS_EVIDENCE, SYMBOL_DECISION): STATE_HAS_DECISION,
    (STATE_HAS_RISK, SYMBOL_RISK): STATE_HAS_RISK,
    (STATE_HAS_RISK, SYMBOL_DECISION): STATE_HAS_DECISION,
    (STATE_HAS_DECISION, SYMBOL_CONFIDENCE): STATE_ACCEPTED,
}


def build_diagnostic_protocol_dfa() -> DeterministicFiniteAutomaton:
    """Build the total DFA for PROTOCOLO_DIAGNOSTICO_V1."""
    transitions: dict[tuple[str, str], str] = {}
    for state in PROTOCOL_STATES:
        for symbol in PROTOCOL_ALPHABET:
            transitions[(state, symbol)] = _VALID_TRANSITIONS.get((state, symbol), STATE_REJECTED)

    return DeterministicFiniteAutomaton(
        name=PROTOCOL_NAME,
        states=PROTOCOL_STATES,
        alphabet=PROTOCOL_ALPHABET,
        transitions=transitions,
        initial_state=STATE_START,
        accept_states=frozenset({STATE_ACCEPTED}),
        trap_state=STATE_REJECTED,
    )


def render_dfa_mermaid(dfa: DeterministicFiniteAutomaton, include_trap_edges: bool = False) -> str:
    """Render a Mermaid stateDiagram-v2 representation of the DFA."""
    lines: list[str] = ["stateDiagram-v2", f"    [*] --> {dfa.initial_state}"]
    ordered_states = sorted(dfa.states)
    ordered_symbols = sorted(dfa.alphabet)

    for state in ordered_states:
        for symbol in ordered_symbols:
            target = dfa.transitions[(state, symbol)]
            if not include_trap_edges and target == dfa.trap_state:
                continue
            lines.append(f"    {state} --> {target} : {symbol}")

    for accept_state in sorted(dfa.accept_states):
        lines.append(f"    {accept_state} --> [*]")

    if not include_trap_edges:
        lines.append(f"    note right of {dfa.trap_state} : Qualquer outra transicao leva a {dfa.trap_state}")

    return "\n".join(lines)
