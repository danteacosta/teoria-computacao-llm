"""Reproducible three-arm benchmark comparing single-shot, ordinary retry, and formal feedback."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

from automato_llm.controller import (
    AutomatonControlledRunner,
    ExecutionAttempt,
    ExecutionOutcome,
    UncontrolledRunner,
)
from automato_llm.protocol import PROTOCOL_NAME, build_diagnostic_protocol_dfa
from automato_llm.providers import FixtureLLMProvider, LLMProvider, ProviderExecutionError

FactualEvaluationStatus = Literal["fixture_annotated", "not_evaluated"]
BranchName = Literal["ordinary_retry", "formal_feedback"]
BranchOrderPolicy = Literal[
    "alternate_by_case",
    "alternate_by_case_formal_first",
    "ordinary_first",
    "formal_first",
]


@dataclass(frozen=True)
class BenchmarkCase:
    """Single curated synthetic benchmark case with fixture-level factual annotation."""

    case_id: str
    category: str
    description: str
    prompt: str
    fixture_factually_correct: bool
    fixture_attempts: tuple[str, ...]


@dataclass(frozen=True)
class ModeMetrics:
    """Aggregate acceptance, rejection, violation, and attempt metrics for one execution mode."""

    accepted_count: int
    rejected_count: int
    acceptance_rate: float
    violation_rate: float
    total_attempts: int
    mean_attempts: float
    recovered_after_retry_count: int


@dataclass(frozen=True)
class CaseComparisonResult:
    """Side-by-side comparison and full attempt evidence across all three benchmark arms."""

    case_id: str
    category: str
    prompt: str
    fixture_factually_correct: bool
    factual_evaluation_status: FactualEvaluationStatus
    factual_evaluation: bool | None
    branch_order: tuple[BranchName, BranchName]
    distinct_provider_invocations: int
    uncontrolled_accepted: bool
    uncontrolled_final_state: str
    uncontrolled_diagnostic: str
    ordinary_retry_accepted: bool
    ordinary_retry_attempts_used: int
    ordinary_retry_final_state: str
    ordinary_retry_diagnostic: str
    controlled_accepted: bool
    controlled_attempts_used: int
    controlled_final_state: str
    controlled_diagnostic: str
    uncontrolled_outcome: ExecutionOutcome
    ordinary_retry_outcome: ExecutionOutcome
    controlled_outcome: ExecutionOutcome


@dataclass(frozen=True)
class BenchmarkReport:
    """Full reproducible comparison report with complete per-attempt evidence and metadata."""

    protocol_name: str
    control_mechanism: str
    experimental_design: str
    branch_order_policy: BranchOrderPolicy
    execution_source: str
    provider_metadata: dict[str, object]
    requested_models: tuple[str, ...]
    observed_models: tuple[str, ...]
    max_attempts: int
    total_cases: int
    total_distinct_provider_invocations: int
    uncontrolled_metrics: ModeMetrics
    ordinary_retry_metrics: ModeMetrics
    controlled_metrics: ModeMetrics
    structurally_accepted_but_factually_false_count: int | None
    case_results: tuple[CaseComparisonResult, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report including full attempt traces into a JSON-compatible dictionary."""
        return asdict(self)


def load_benchmark_cases(dataset_path: Path) -> tuple[BenchmarkCase, ...]:
    """Load curated benchmark cases from a JSON file."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = [
        BenchmarkCase(
            case_id=item["case_id"],
            category=item["category"],
            description=item["description"],
            prompt=item["prompt"],
            fixture_factually_correct=bool(
                item.get("fixture_factually_correct", item.get("factually_correct", True))
            ),
            fixture_attempts=tuple(item["fixture_attempts"]),
        )
        for item in raw["cases"]
    ]
    return tuple(cases)


def resolve_branch_order(
    case_index: int,
    policy: BranchOrderPolicy,
) -> tuple[BranchName, BranchName]:
    """Determine the execution order of ordinary vs formal retry branches for a case."""
    if policy == "ordinary_first":
        return ("ordinary_retry", "formal_feedback")
    if policy == "formal_first":
        return ("formal_feedback", "ordinary_retry")
    if policy == "alternate_by_case":
        return (
            ("ordinary_retry", "formal_feedback")
            if case_index % 2 == 0
            else ("formal_feedback", "ordinary_retry")
        )
    if policy == "alternate_by_case_formal_first":
        return (
            ("formal_feedback", "ordinary_retry")
            if case_index % 2 == 0
            else ("ordinary_retry", "formal_feedback")
        )
    raise ValueError(f"branch_order_policy invalida: '{policy}'.")


def run_benchmark(
    cases: Sequence[BenchmarkCase],
    provider: LLMProvider,
    max_attempts: int = 3,
    journal_path: Path | None = None,
    branch_order_policy: BranchOrderPolicy = "alternate_by_case",
) -> BenchmarkReport:
    """Run paired single-shot, ordinary retry, and formal-feedback retry over the same cases."""
    dfa = build_diagnostic_protocol_dfa()
    uncontrolled_runner = UncontrolledRunner(provider=provider, dfa=dfa)
    ordinary_runner = AutomatonControlledRunner(
        provider=provider,
        dfa=dfa,
        max_attempts=max_attempts,
        feedback_policy="none",
    )
    controlled_runner = AutomatonControlledRunner(
        provider=provider,
        dfa=dfa,
        max_attempts=max_attempts,
        feedback_policy="formal_diagnostic",
    )

    is_fixture = provider.is_fixture
    comparisons: list[CaseComparisonResult] = []
    requested_models: set[str] = set()
    observed_models: set[str] = set()
    uncontrolled_accepted = 0
    ordinary_accepted = 0
    ordinary_total_attempts = 0
    ordinary_recovered_count = 0
    controlled_accepted = 0
    controlled_total_attempts = 0
    controlled_recovered_count = 0
    total_distinct_invocations = 0
    structural_true_factual_false = 0

    if journal_path is not None:
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        journal_path.write_text("", encoding="utf-8")

    for case_index, case in enumerate(cases):
        case_branch_order = resolve_branch_order(case_index, branch_order_policy)
        partial_attempts: list[dict[str, Any]] = []
        active_branch: str = "single_shot"

        try:
            unc = uncontrolled_runner.execute(case_id=case.case_id, prompt=case.prompt)
            shared_initial = unc.attempts[0]
            _preserve_partial_attempt(partial_attempts, "single_shot", shared_initial)
            branch_outcomes: dict[BranchName, ExecutionOutcome] = {}
            for branch_name in case_branch_order:
                active_branch = branch_name
                runner = ordinary_runner if branch_name == "ordinary_retry" else controlled_runner
                branch_outcomes[branch_name] = runner.execute(
                    case_id=case.case_id,
                    prompt=case.prompt,
                    initial_attempt=shared_initial,
                    on_attempt=partial(_preserve_partial_attempt, partial_attempts, branch_name),
                )
            ordinary = branch_outcomes["ordinary_retry"]
            ctl = branch_outcomes["formal_feedback"]
        except ProviderExecutionError as exc:
            if journal_path is not None:
                _append_journal_record(
                    journal_path,
                    {
                        "status": "batch_interrupted",
                        "completed_cases": len(comparisons),
                        "total_cases": len(cases),
                        "failed_case_id": case.case_id,
                        "failed_branch": active_branch,
                        "partial_attempts": partial_attempts,
                        "branch_order": list(case_branch_order),
                        "error": str(exc),
                    },
                )
            raise

        for attempt in (*unc.attempts, *ordinary.attempts, *ctl.attempts):
            if attempt.requested_model:
                requested_models.add(attempt.requested_model)
            if attempt.observed_model:
                observed_models.add(attempt.observed_model)
            for model_name in attempt.observed_models:
                observed_models.add(model_name)

        factual_status: FactualEvaluationStatus = (
            "fixture_annotated" if is_fixture else "not_evaluated"
        )
        factual_value: bool | None = case.fixture_factually_correct if is_fixture else None

        distinct_calls = 1 + (ordinary.attempts_used - 1) + (ctl.attempts_used - 1)
        total_distinct_invocations += distinct_calls

        if unc.accepted:
            uncontrolled_accepted += 1
        if ordinary.accepted:
            ordinary_accepted += 1
            if ordinary.attempts_used > 1:
                ordinary_recovered_count += 1
        if ctl.accepted:
            controlled_accepted += 1
            if ctl.attempts_used > 1:
                controlled_recovered_count += 1
            if factual_value is False:
                structural_true_factual_false += 1
        ordinary_total_attempts += ordinary.attempts_used
        controlled_total_attempts += ctl.attempts_used

        comparison = CaseComparisonResult(
            case_id=case.case_id,
            category=case.category,
            prompt=case.prompt,
            fixture_factually_correct=case.fixture_factually_correct,
            factual_evaluation_status=factual_status,
            factual_evaluation=factual_value,
            branch_order=case_branch_order,
            distinct_provider_invocations=distinct_calls,
            uncontrolled_accepted=unc.accepted,
            uncontrolled_final_state=unc.final_validation.run_result.final_state,
            uncontrolled_diagnostic=unc.final_validation.diagnostic,
            ordinary_retry_accepted=ordinary.accepted,
            ordinary_retry_attempts_used=ordinary.attempts_used,
            ordinary_retry_final_state=ordinary.final_validation.run_result.final_state,
            ordinary_retry_diagnostic=ordinary.final_validation.diagnostic,
            controlled_accepted=ctl.accepted,
            controlled_attempts_used=ctl.attempts_used,
            controlled_final_state=ctl.final_validation.run_result.final_state,
            controlled_diagnostic=ctl.final_validation.diagnostic,
            uncontrolled_outcome=unc,
            ordinary_retry_outcome=ordinary,
            controlled_outcome=ctl,
        )
        comparisons.append(comparison)
        if journal_path is not None:
            _append_journal_record(
                journal_path,
                {
                    "status": "case_completed",
                    "case_result": asdict(comparison),
                },
            )

    total = len(cases)
    uncontrolled_metrics = _build_mode_metrics(
        total=total,
        accepted=uncontrolled_accepted,
        total_attempts=total,
        recovered=0,
    )
    ordinary_metrics = _build_mode_metrics(
        total=total,
        accepted=ordinary_accepted,
        total_attempts=ordinary_total_attempts,
        recovered=ordinary_recovered_count,
    )
    controlled_metrics = _build_mode_metrics(
        total=total,
        accepted=controlled_accepted,
        total_attempts=controlled_total_attempts,
        recovered=controlled_recovered_count,
    )

    return BenchmarkReport(
        protocol_name=PROTOCOL_NAME,
        control_mechanism="post_hoc_dfa_validation_with_bounded_retry",
        experimental_design="paired_first_attempt_three_arm_single_shot_ordinary_and_formal_retry",
        branch_order_policy=branch_order_policy,
        execution_source=provider.source_label,
        provider_metadata=dict(provider.metadata),
        requested_models=tuple(sorted(requested_models)),
        observed_models=tuple(sorted(observed_models)),
        max_attempts=max_attempts,
        total_cases=total,
        total_distinct_provider_invocations=total_distinct_invocations,
        uncontrolled_metrics=uncontrolled_metrics,
        ordinary_retry_metrics=ordinary_metrics,
        controlled_metrics=controlled_metrics,
        structurally_accepted_but_factually_false_count=(
            structural_true_factual_false if is_fixture else None
        ),
        case_results=tuple(comparisons),
    )


def run_offline_benchmark(
    cases: Sequence[BenchmarkCase],
    max_attempts: int = 3,
    journal_path: Path | None = None,
    branch_order_policy: BranchOrderPolicy = "alternate_by_case",
) -> BenchmarkReport:
    """Run the deterministic offline comparison using curated synthetic fixtures."""
    provider = FixtureLLMProvider(
        {case.case_id: case.fixture_attempts for case in cases}
    )
    return run_benchmark(
        cases=cases,
        provider=provider,
        max_attempts=max_attempts,
        journal_path=journal_path,
        branch_order_policy=branch_order_policy,
    )


def _build_mode_metrics(
    total: int,
    accepted: int,
    total_attempts: int,
    recovered: int,
) -> ModeMetrics:
    rejected = total - accepted
    return ModeMetrics(
        accepted_count=accepted,
        rejected_count=rejected,
        acceptance_rate=round(accepted / total, 4) if total else 0.0,
        violation_rate=round(rejected / total, 4) if total else 0.0,
        total_attempts=total_attempts,
        mean_attempts=round(total_attempts / total, 4) if total else 0.0,
        recovered_after_retry_count=recovered,
    )


def _append_journal_record(journal_path: Path, record: dict[str, Any]) -> None:
    with journal_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def _preserve_partial_attempt(
    partial_attempts: list[dict[str, Any]], branch: str, attempt: ExecutionAttempt
) -> None:
    partial_attempts.append({"branch": branch, "attempt": asdict(attempt)})
