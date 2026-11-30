"""Formal Deterministic Finite Automaton (DFA) engine with invariant checks and tracing."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

FailureKind = Literal["EMPTY_SEQUENCE", "INVALID_TRANSITION", "INCOMPLETE_SEQUENCE"]


class AutomatonDefinitionError(ValueError):
    """Raised when a DFA specification violates formal 5-tuple invariants."""


@dataclass(frozen=True)
class TransitionStep:
    """Single observed transition step during a DFA run."""

    step_index: int
    from_state: str
    symbol: str
    to_state: str
    accepted_transition: bool
    expected_symbols: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class AutomatonRunResult:
    """Complete decision and step-by-step execution trace of a DFA run."""

    accepted: bool
    final_state: str
    trace: tuple[TransitionStep, ...]
    failure_kind: FailureKind | None
    failure_step_index: int | None
    expected_symbols: tuple[str, ...]
    diagnostic: str


@dataclass(frozen=True)
class DeterministicFiniteAutomaton:
    """Total Deterministic Finite Automaton M = (Q, Sigma, delta, q0, F) with explicit trap state."""

    name: str
    states: frozenset[str]
    alphabet: frozenset[str]
    transitions: dict[tuple[str, str], str]
    initial_state: str
    accept_states: frozenset[str]
    trap_state: str

    def __post_init__(self) -> None:
        invariants = self.verify_invariants()
        failed = [name for name, passed in invariants.items() if not passed]
        if failed:
            raise AutomatonDefinitionError(
                f"Definicao invalida de AFD '{self.name}': invariantes violadas: {', '.join(failed)}"
            )

    def verify_invariants(self) -> dict[str, bool]:
        """Return formal invariant checks for totality, closure, reachability, and trap absorption."""
        initial_valid = self.initial_state in self.states
        accept_subset = self.accept_states.issubset(self.states)
        trap_valid = self.trap_state in self.states and self.trap_state not in self.accept_states

        expected_pairs = {(state, symbol) for state in self.states for symbol in self.alphabet}
        actual_pairs = set(self.transitions.keys())
        targets_valid = all(target in self.states for target in self.transitions.values())
        is_total = actual_pairs == expected_pairs and targets_valid

        trap_absorbing = trap_valid and all(
            self.transitions.get((self.trap_state, symbol)) == self.trap_state
            for symbol in self.alphabet
        )

        reachable = self._reachable_states() if (initial_valid and is_total) else frozenset()
        accept_reachable = bool(self.accept_states) and self.accept_states.issubset(reachable)

        return {
            "initial_state_in_states": initial_valid,
            "accept_states_subset_of_states": accept_subset,
            "trap_state_in_states": trap_valid,
            "transition_function_is_total": is_total,
            "trap_state_is_absorbing": trap_absorbing,
            "accept_states_reachable_from_initial": accept_reachable,
        }

    def valid_symbols_from(self, state: str) -> tuple[str, ...]:
        """Return sorted alphabet symbols that do not transition into the trap state."""
        if state not in self.states:
            raise ValueError(f"Estado desconhecido: '{state}'")
        return tuple(
            sorted(
                symbol
                for symbol in self.alphabet
                if self.transitions[(state, symbol)] != self.trap_state
            )
        )

    def run(self, symbols: Iterable[str]) -> AutomatonRunResult:
        """Execute the DFA over a finite sequence of symbols and return the full trace."""
        sequence = tuple(symbols)
        current_state = self.initial_state
        steps: list[TransitionStep] = []
        first_failure_index: int | None = None
        first_failure_expected: tuple[str, ...] = ()
        first_failure_diagnostic = ""

        if not sequence:
            expected = self.valid_symbols_from(self.initial_state)
            accepted = self.initial_state in self.accept_states
            return AutomatonRunResult(
                accepted=accepted,
                final_state=self.initial_state,
                trace=(),
                failure_kind=None if accepted else "EMPTY_SEQUENCE",
                failure_step_index=None,
                expected_symbols=() if accepted else expected,
                diagnostic=(
                    "Sequencia vazia aceita pelo estado inicial."
                    if accepted
                    else f"Sequencia vazia rejeitada no estado '{self.initial_state}'; esperado: {', '.join(expected)}."
                ),
            )

        for index, symbol in enumerate(sequence):
            if symbol not in self.alphabet:
                raise ValueError(
                    f"Simbolo '{symbol}' fora do alfabeto do AFD '{self.name}'."
                )
            expected = self.valid_symbols_from(current_state)
            next_state = self.transitions[(current_state, symbol)]
            transition_ok = next_state != self.trap_state
            reason = self._build_step_reason(current_state, symbol, next_state, expected)

            if not transition_ok and first_failure_index is None:
                first_failure_index = index
                first_failure_expected = expected
                first_failure_diagnostic = reason

            steps.append(
                TransitionStep(
                    step_index=index,
                    from_state=current_state,
                    symbol=symbol,
                    to_state=next_state,
                    accepted_transition=transition_ok,
                    expected_symbols=expected,
                    reason=reason,
                )
            )
            current_state = next_state

        if current_state in self.accept_states:
            return AutomatonRunResult(
                accepted=True,
                final_state=current_state,
                trace=tuple(steps),
                failure_kind=None,
                failure_step_index=None,
                expected_symbols=(),
                diagnostic=f"Sequencia aceita no estado final '{current_state}' apos {len(steps)} transicoes.",
            )

        if first_failure_index is not None:
            return AutomatonRunResult(
                accepted=False,
                final_state=current_state,
                trace=tuple(steps),
                failure_kind="INVALID_TRANSITION",
                failure_step_index=first_failure_index,
                expected_symbols=first_failure_expected,
                diagnostic=first_failure_diagnostic,
            )

        expected_at_end = self.valid_symbols_from(current_state)
        return AutomatonRunResult(
            accepted=False,
            final_state=current_state,
            trace=tuple(steps),
            failure_kind="INCOMPLETE_SEQUENCE",
            failure_step_index=len(steps) - 1,
            expected_symbols=expected_at_end,
            diagnostic=(
                f"Sequencia incompleta: terminou no estado nao final '{current_state}'; "
                f"proximos simbolos validos: {', '.join(expected_at_end)}."
            ),
        )

    def _reachable_states(self) -> frozenset[str]:
        visited: set[str] = {self.initial_state}
        queue: deque[str] = deque([self.initial_state])
        while queue:
            state = queue.popleft()
            for symbol in self.alphabet:
                target = self.transitions[(state, symbol)]
                if target not in visited:
                    visited.add(target)
                    queue.append(target)
        return frozenset(visited)

    def _build_step_reason(
        self,
        from_state: str,
        symbol: str,
        to_state: str,
        expected: tuple[str, ...],
    ) -> str:
        if to_state != self.trap_state:
            return f"Transicao valida: {from_state} --({symbol})--> {to_state}."
        if from_state == self.trap_state:
            return f"Estado absorvente '{self.trap_state}' mantido ao ler '{symbol}'."
        if not expected:
            return (
                f"Transicao rejeitada em '{from_state}': protocolo ja concluido, "
                f"nenhum simbolo adicional e permitido (recebido '{symbol}')."
            )
        return (
            f"Transicao rejeitada em '{from_state}': recebido '{symbol}', "
            f"esperado um de [{', '.join(expected)}]."
        )
