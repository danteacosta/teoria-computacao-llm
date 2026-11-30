"""Post-hoc automaton validation and bounded feedback-driven retry controllers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from automato_llm.dfa import AutomatonRunResult, DeterministicFiniteAutomaton
from automato_llm.extractor import ExtractedEvent, extract_protocol_events
from automato_llm.providers import LLMProvider, build_experimental_prompt

ControlMode = Literal["uncontrolled", "ordinary_retry_post_hoc", "automaton_controlled_post_hoc"]
RetryFeedbackPolicy = Literal["formal_diagnostic", "none"]


@dataclass(frozen=True)
class ProtocolValidationResult:
    """Combined result of deterministic event extraction and DFA recognition."""

    raw_text: str
    events: tuple[ExtractedEvent, ...]
    run_result: AutomatonRunResult
    diagnostic: str

    @property
    def accepted(self) -> bool:
        """Return True iff the extracted symbol stream is accepted by the DFA."""
        return self.run_result.accepted


@dataclass(frozen=True)
class ExecutionAttempt:
    """Record of a single LLM generation attempt and its formal DFA validation."""

    attempt_number: int
    effective_prompt: str
    raw_output: str
    feedback_prompt: str | None
    requested_model: str | None
    observed_model: str | None
    observed_models: tuple[str, ...]
    token_usage: dict[str, int] | None
    validation: ProtocolValidationResult


@dataclass(frozen=True)
class ExecutionOutcome:
    """Outcome of running a case under either uncontrolled or automaton-controlled mode."""

    case_id: str
    mode: ControlMode
    source_label: str
    accepted: bool
    attempts_used: int
    max_attempts: int
    final_output: str | None
    final_validation: ProtocolValidationResult
    attempts: tuple[ExecutionAttempt, ...]


def validate_text_against_protocol(
    raw_text: str,
    dfa: DeterministicFiniteAutomaton,
) -> ProtocolValidationResult:
    """Extract discrete protocol events from raw text and run the formal DFA."""
    events = extract_protocol_events(raw_text)
    run_result = dfa.run(event.symbol for event in events)
    diagnostic = _compose_diagnostic(events, run_result)
    return ProtocolValidationResult(
        raw_text=raw_text,
        events=events,
        run_result=run_result,
        diagnostic=diagnostic,
    )


def build_formal_feedback_prompt(validation: ProtocolValidationResult) -> str:
    """Translate a formal DFA rejection into a concise repair instruction for the next attempt."""
    expected = ", ".join(validation.run_result.expected_symbols) or "nenhum simbolo adicional"
    return (
        "Sua resposta anterior foi rejeitada pelo automato finito do protocolo.\n"
        f"Diagnostico formal: {validation.diagnostic}\n"
        f"Estado final observado: {validation.run_result.final_state}.\n"
        f"Simbolos validos esperados no ponto da falha: {expected}.\n"
        "Reescreva a resposta inteira obedecendo estritamente: "
        "[INTENT], um ou mais [EVIDENCE], zero ou mais [RISK], [DECISION], [CONFIDENCE] LOW|MEDIUM|HIGH."
    )


class UncontrolledRunner:
    """Baseline runner: accepts a single raw LLM output without retry, auditing it post-hoc."""

    def __init__(self, provider: LLMProvider, dfa: DeterministicFiniteAutomaton) -> None:
        self._provider = provider
        self._dfa = dfa

    def execute(self, case_id: str, prompt: str) -> ExecutionOutcome:
        """Generate one raw output and audit whether it satisfies the DFA protocol."""
        effective_prompt = build_experimental_prompt(prompt, feedback_prompt=None)
        generation = self._provider.generate_with_metadata(
            case_id=case_id,
            prompt=prompt,
            attempt_number=1,
            feedback_prompt=None,
        )
        validation = validate_text_against_protocol(generation.text, self._dfa)
        attempt = ExecutionAttempt(
            attempt_number=1,
            effective_prompt=effective_prompt,
            raw_output=generation.text,
            feedback_prompt=None,
            requested_model=generation.requested_model,
            observed_model=generation.observed_model,
            observed_models=generation.observed_models,
            token_usage=generation.token_usage,
            validation=validation,
        )
        return ExecutionOutcome(
            case_id=case_id,
            mode="uncontrolled",
            source_label=self._provider.source_label,
            accepted=validation.accepted,
            attempts_used=1,
            max_attempts=1,
            final_output=generation.text,
            final_validation=validation,
            attempts=(attempt,),
        )


class AutomatonControlledRunner:
    """Post-hoc DFA gate with bounded retries using either formal diagnostics or ordinary retry."""

    def __init__(
        self,
        provider: LLMProvider,
        dfa: DeterministicFiniteAutomaton,
        max_attempts: int = 3,
        feedback_policy: RetryFeedbackPolicy = "formal_diagnostic",
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts deve ser um inteiro positivo (>= 1).")
        if feedback_policy not in {"formal_diagnostic", "none"}:
            raise ValueError(f"feedback_policy invalida: '{feedback_policy}'.")
        self._provider = provider
        self._dfa = dfa
        self._max_attempts = max_attempts
        self._feedback_policy: RetryFeedbackPolicy = feedback_policy

    @property
    def mode(self) -> ControlMode:
        """Return the control mode label corresponding to this runner's feedback policy."""
        return (
            "automaton_controlled_post_hoc"
            if self._feedback_policy == "formal_diagnostic"
            else "ordinary_retry_post_hoc"
        )

    def _next_feedback(self, validation: ProtocolValidationResult) -> str | None:
        if self._feedback_policy == "formal_diagnostic":
            return build_formal_feedback_prompt(validation)
        return None

    def execute(
        self,
        case_id: str,
        prompt: str,
        initial_attempt: ExecutionAttempt | None = None,
        on_attempt: Callable[[ExecutionAttempt], None] | None = None,
    ) -> ExecutionOutcome:
        """Run bounded retries, optionally observing each newly generated validated attempt."""
        attempts: list[ExecutionAttempt] = []
        feedback_prompt: str | None = None
        last_validation: ProtocolValidationResult | None = None
        start_attempt = 1

        if initial_attempt is not None:
            attempts.append(initial_attempt)
            last_validation = initial_attempt.validation
            if initial_attempt.validation.accepted:
                return ExecutionOutcome(
                    case_id=case_id,
                    mode=self.mode,
                    source_label=self._provider.source_label,
                    accepted=True,
                    attempts_used=1,
                    max_attempts=self._max_attempts,
                    final_output=initial_attempt.raw_output,
                    final_validation=initial_attempt.validation,
                    attempts=tuple(attempts),
                )
            feedback_prompt = self._next_feedback(initial_attempt.validation)
            start_attempt = 2

        for attempt_number in range(start_attempt, self._max_attempts + 1):
            effective_prompt = build_experimental_prompt(prompt, feedback_prompt=feedback_prompt)
            generation = self._provider.generate_with_metadata(
                case_id=case_id,
                prompt=prompt,
                attempt_number=attempt_number,
                feedback_prompt=feedback_prompt,
            )
            validation = validate_text_against_protocol(generation.text, self._dfa)
            attempts.append(
                ExecutionAttempt(
                    attempt_number=attempt_number,
                    effective_prompt=effective_prompt,
                    raw_output=generation.text,
                    feedback_prompt=feedback_prompt,
                    requested_model=generation.requested_model,
                    observed_model=generation.observed_model,
                    observed_models=generation.observed_models,
                    token_usage=generation.token_usage,
                    validation=validation,
                )
            )
            if on_attempt is not None:
                on_attempt(attempts[-1])
            last_validation = validation
            if validation.accepted:
                return ExecutionOutcome(
                    case_id=case_id,
                    mode=self.mode,
                    source_label=self._provider.source_label,
                    accepted=True,
                    attempts_used=attempt_number,
                    max_attempts=self._max_attempts,
                    final_output=generation.text,
                    final_validation=validation,
                    attempts=tuple(attempts),
                )
            feedback_prompt = self._next_feedback(validation)

        assert last_validation is not None
        return ExecutionOutcome(
            case_id=case_id,
            mode=self.mode,
            source_label=self._provider.source_label,
            accepted=False,
            attempts_used=len(attempts),
            max_attempts=self._max_attempts,
            final_output=None,
            final_validation=last_validation,
            attempts=tuple(attempts),
        )


def _compose_diagnostic(
    events: tuple[ExtractedEvent, ...],
    run_result: AutomatonRunResult,
) -> str:
    if run_result.accepted or run_result.failure_step_index is None:
        return run_result.diagnostic
    failing_event = events[run_result.failure_step_index]
    if failing_event.extraction_error:
        return f"{failing_event.extraction_error} {run_result.diagnostic}"
    return f"Linha {failing_event.line_number}: {run_result.diagnostic}"
