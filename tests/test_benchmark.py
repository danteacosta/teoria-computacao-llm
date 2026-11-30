"""Integration tests for reproducible benchmark comparison, factual separation, and full evidence."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from collections.abc import Iterator
from pathlib import Path

from automato_llm.benchmark import load_benchmark_cases, run_benchmark, run_offline_benchmark
from automato_llm.providers import ClaudeCLIProvider, GenerationResult, ProviderExecutionError

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "benchmark_cases.json"


class _StubRealProvider:
    """Minimal non-fixture provider double simulating a real LLM answering accurately."""

    @property
    def source_label(self) -> str:
        return "real_llm_stub:test-model"

    @property
    def is_fixture(self) -> bool:
        return False

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "provider_type": "stub_real_llm",
            "model": "test-model",
            "source_label": self.source_label,
        }

    def generate(
        self,
        case_id: str,
        prompt: str,
        attempt_number: int,
        feedback_prompt: str | None = None,
    ) -> str:
        return self.generate_with_metadata(
            case_id=case_id,
            prompt=prompt,
            attempt_number=attempt_number,
            feedback_prompt=feedback_prompt,
        ).text

    def generate_with_metadata(
        self,
        case_id: str,
        prompt: str,
        attempt_number: int,
        feedback_prompt: str | None = None,
    ) -> GenerationResult:
        return GenerationResult(
            text=(
                "[INTENT] Classificar corretamente a linguagem L = {a^n b^n | n >= 0}.\n"
                "[EVIDENCE] Pelo lema do bombeamento para linguagens regulares, L nao e regular.\n"
                "[DECISION] L e livre de contexto e nao regular.\n"
                "[CONFIDENCE] HIGH"
            ),
            requested_model="test-model",
            observed_model="test-model-resolved",
            token_usage={"input_tokens": 50, "output_tokens": 40},
        )


class BenchmarkIntegrationTests(unittest.TestCase):
    def test_offline_benchmark_compares_uncontrolled_vs_controlled_deterministically(self) -> None:
        cases = load_benchmark_cases(DATA_PATH)
        report = run_offline_benchmark(cases=cases, max_attempts=3)

        self.assertEqual(report.execution_source, "fixture_offline")
        self.assertEqual(report.total_cases, len(cases))
        self.assertGreaterEqual(report.total_cases, 10)
        self.assertGreater(
            report.controlled_metrics.accepted_count,
            report.uncontrolled_metrics.accepted_count,
        )
        self.assertGreater(report.controlled_metrics.rejected_count, 0)
        self.assertGreater(report.controlled_metrics.total_attempts, report.total_cases)
        self.assertEqual(report.uncontrolled_metrics.total_attempts, report.total_cases)

    def test_offline_benchmark_annotates_fixture_factual_counterexample_and_preserves_full_evidence(
        self,
    ) -> None:
        cases = load_benchmark_cases(DATA_PATH)
        report = run_offline_benchmark(cases=cases, max_attempts=3)
        serialized = report.to_dict()

        semantic_cases = [
            item
            for item in report.case_results
            if item.category == "structurally_valid_factually_false"
        ]
        self.assertGreaterEqual(len(semantic_cases), 1)
        self.assertEqual(semantic_cases[0].factual_evaluation_status, "fixture_annotated")
        self.assertFalse(semantic_cases[0].factual_evaluation)
        self.assertEqual(report.structurally_accepted_but_factually_false_count, 1)

        self.assertIn("provider_metadata", serialized)
        recovered_case = next(
            item
            for item in serialized["case_results"]
            if item["case_id"] == "invalid-01-skip-evidence-recovers"
        )
        self.assertEqual(len(recovered_case["uncontrolled_outcome"]["attempts"]), 1)
        self.assertEqual(len(recovered_case["controlled_outcome"]["attempts"]), 2)
        first_attempt = recovered_case["controlled_outcome"]["attempts"][0]
        second_attempt = recovered_case["controlled_outcome"]["attempts"][1]
        self.assertIn("raw_output", first_attempt)
        self.assertIn("effective_prompt", first_attempt)
        self.assertTrue(first_attempt["validation"]["run_result"]["trace"])
        self.assertIsNotNone(second_attempt["feedback_prompt"])

    def test_real_provider_benchmark_marks_factual_evaluation_as_not_evaluated(self) -> None:
        cases = load_benchmark_cases(DATA_PATH)
        semantic_only = [
            case for case in cases if case.category == "structurally_valid_factually_false"
        ]
        report = run_benchmark(cases=semantic_only, provider=_StubRealProvider(), max_attempts=2)

        self.assertEqual(report.execution_source, "real_llm_stub:test-model")
        self.assertEqual(report.requested_models, ("test-model",))
        self.assertEqual(report.observed_models, ("test-model-resolved",))
        self.assertIsNone(report.structurally_accepted_but_factually_false_count)
        item = report.case_results[0]
        self.assertTrue(item.controlled_accepted)
        self.assertFalse(item.fixture_factually_correct)
        self.assertEqual(item.factual_evaluation_status, "not_evaluated")
        self.assertIsNone(item.factual_evaluation)
        self.assertEqual(
            item.controlled_outcome.attempts[0].requested_model,
            "test-model",
        )
        self.assertEqual(
            item.controlled_outcome.attempts[0].observed_model,
            "test-model-resolved",
        )
        self.assertEqual(
            item.controlled_outcome.attempts[0].token_usage,
            {"input_tokens": 50, "output_tokens": 40},
        )

    def test_benchmark_reuses_same_first_attempt_across_modes_with_variable_provider(self) -> None:
        calls: list[tuple[str, int, str | None]] = []

        class _VariableProvider:
            def __init__(self) -> None:
                self._seq = [
                    (
                        "[INTENT] Resposta valida unica.\n"
                        "[EVIDENCE] Primeira amostra ja obedece ao protocolo.\n"
                        "[DECISION] Nao repetir chamada no modo controlado.\n"
                        "[CONFIDENCE] HIGH"
                    ),
                    (
                        "[INTENT] Segunda chamada invalida na tentativa 1.\n"
                        "[DECISION] Pulou evidencia.\n"
                        "[CONFIDENCE] HIGH"
                    ),
                    (
                        "[INTENT] Ordinary retry tentativa 2 ainda invalida.\n"
                        "[DECISION] Ainda sem evidencia.\n"
                        "[CONFIDENCE] HIGH"
                    ),
                    (
                        "[INTENT] Ordinary retry tentativa 3 ainda invalida.\n"
                        "[DECISION] Esgotou limite sem evidencia.\n"
                        "[CONFIDENCE] HIGH"
                    ),
                    (
                        "[INTENT] Formal feedback tentativa 2 corrigida.\n"
                        "[EVIDENCE] Evidencia adicionada apos diagnostico.\n"
                        "[DECISION] Agora valido.\n"
                        "[CONFIDENCE] HIGH"
                    ),
                ]
                self._cursor = 0

            @property
            def source_label(self) -> str:
                return "real_llm_variable:test"

            @property
            def is_fixture(self) -> bool:
                return False

            @property
            def metadata(self) -> dict[str, object]:
                return {"provider_type": "variable_stub"}

            def generate(
                self,
                case_id: str,
                prompt: str,
                attempt_number: int,
                feedback_prompt: str | None = None,
            ) -> str:
                return self.generate_with_metadata(
                    case_id=case_id,
                    prompt=prompt,
                    attempt_number=attempt_number,
                    feedback_prompt=feedback_prompt,
                ).text

            def generate_with_metadata(
                self,
                case_id: str,
                prompt: str,
                attempt_number: int,
                feedback_prompt: str | None = None,
            ) -> GenerationResult:
                calls.append((case_id, attempt_number, feedback_prompt))
                text = self._seq[self._cursor]
                self._cursor += 1
                return GenerationResult(
                    text=text,
                    requested_model="variable-model",
                    observed_model=None,
                )

        cases = load_benchmark_cases(DATA_PATH)[:2]
        report = run_benchmark(
            cases=cases,
            provider=_VariableProvider(),
            max_attempts=3,
            branch_order_policy="ordinary_first",
        )

        self.assertEqual(
            report.experimental_design,
            "paired_first_attempt_three_arm_single_shot_ordinary_and_formal_retry",
        )
        self.assertEqual(report.branch_order_policy, "ordinary_first")
        self.assertEqual(len(calls), 5)
        self.assertEqual(report.total_distinct_provider_invocations, 5)
        self.assertEqual(calls[0][1], 1)
        self.assertEqual(calls[1][1], 1)
        self.assertEqual(calls[2][1], 2)
        self.assertIsNone(calls[2][2])
        self.assertEqual(calls[3][1], 3)
        self.assertIsNone(calls[3][2])
        self.assertEqual(calls[4][1], 2)
        self.assertIsNotNone(calls[4][2])

        first_case, second_case = report.case_results
        self.assertEqual(
            first_case.uncontrolled_outcome.attempts[0].raw_output,
            first_case.ordinary_retry_outcome.attempts[0].raw_output,
        )
        self.assertEqual(
            first_case.uncontrolled_outcome.attempts[0].raw_output,
            first_case.controlled_outcome.attempts[0].raw_output,
        )
        self.assertEqual(first_case.ordinary_retry_attempts_used, 1)
        self.assertEqual(first_case.controlled_attempts_used, 1)
        self.assertEqual(first_case.distinct_provider_invocations, 1)

        self.assertEqual(
            second_case.uncontrolled_outcome.attempts[0].raw_output,
            second_case.ordinary_retry_outcome.attempts[0].raw_output,
        )
        self.assertEqual(
            second_case.uncontrolled_outcome.attempts[0].raw_output,
            second_case.controlled_outcome.attempts[0].raw_output,
        )
        self.assertFalse(second_case.uncontrolled_accepted)
        self.assertFalse(second_case.ordinary_retry_accepted)
        self.assertEqual(second_case.ordinary_retry_attempts_used, 3)
        self.assertTrue(second_case.controlled_accepted)
        self.assertEqual(second_case.controlled_attempts_used, 2)
        self.assertEqual(second_case.distinct_provider_invocations, 4)
        self.assertEqual(second_case.branch_order, ("ordinary_retry", "formal_feedback"))
        self.assertEqual(
            second_case.ordinary_retry_outcome.attempts[1].raw_output
            != second_case.controlled_outcome.attempts[1].raw_output,
            True,
        )
        self.assertEqual(report.ordinary_retry_metrics.accepted_count, 1)
        self.assertEqual(report.ordinary_retry_metrics.total_attempts, 4)
        self.assertEqual(report.controlled_metrics.accepted_count, 2)
        self.assertEqual(report.controlled_metrics.total_attempts, 3)

    def test_benchmark_journal_preserves_completed_cases_and_marks_interruption_on_provider_error(
        self,
    ) -> None:
        class _FailOnSecondCaseProvider:
            def __init__(self) -> None:
                self._count = 0

            @property
            def source_label(self) -> str:
                return "real_llm_flaky:test"

            @property
            def is_fixture(self) -> bool:
                return False

            @property
            def metadata(self) -> dict[str, object]:
                return {"provider_type": "flaky_stub"}

            def generate(
                self,
                case_id: str,
                prompt: str,
                attempt_number: int,
                feedback_prompt: str | None = None,
            ) -> str:
                return self.generate_with_metadata(
                    case_id=case_id,
                    prompt=prompt,
                    attempt_number=attempt_number,
                    feedback_prompt=feedback_prompt,
                ).text

            def generate_with_metadata(
                self,
                case_id: str,
                prompt: str,
                attempt_number: int,
                feedback_prompt: str | None = None,
            ) -> GenerationResult:
                self._count += 1
                if self._count > 1:
                    raise ProviderExecutionError("HTTP 429 simulado")
                return GenerationResult(
                    text=(
                        "[INTENT] Caso 1 concluido.\n"
                        "[EVIDENCE] Resposta valida antes da interrupcao.\n"
                        "[DECISION] Aceitar caso 1.\n"
                        "[CONFIDENCE] HIGH"
                    ),
                    observed_model="claude-opus-5-5",
                    observed_models=("claude-opus-5-5",),
                )

        cases = load_benchmark_cases(DATA_PATH)[:2]
        with tempfile.TemporaryDirectory() as tmp_dir:
            journal_path = Path(tmp_dir) / "journal.jsonl"
            with self.assertRaises(ProviderExecutionError):
                run_benchmark(
                    cases=cases,
                    provider=_FailOnSecondCaseProvider(),
                    max_attempts=2,
                    journal_path=journal_path,
                )

            records = [
                json.loads(line)
                for line in journal_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["status"], "case_completed")
            self.assertEqual(records[0]["case_result"]["case_id"], cases[0].case_id)
            self.assertEqual(records[1]["status"], "batch_interrupted")
            self.assertEqual(records[1]["completed_cases"], 1)
            self.assertEqual(records[1]["total_cases"], 2)
            self.assertEqual(records[1]["failed_case_id"], cases[1].case_id)

    def test_interrupted_retry_retains_completed_generations_and_previous_case_evidence(self) -> None:
        valid = "[INTENT] Valid.\n[EVIDENCE] Present.\n[DECISION] Accept.\n[CONFIDENCE] HIGH"
        invalid = "[INTENT] Generated but missing evidence.\n[DECISION] Retry.\n[CONFIDENCE] HIGH"
        for failed_branch, outputs, expected_branches in (
            ("ordinary_retry", [valid, invalid, None], ["single_shot"]),
            (
                "formal_feedback",
                [valid, invalid, valid, invalid + " trailing", None],
                ["single_shot", "ordinary_retry", "formal_feedback"],
            ),
        ):
            with self.subTest(failed_branch=failed_branch), tempfile.TemporaryDirectory() as tmp:
                remaining = iter(outputs)

                def external_process(
                    cmd: list[str],
                    *,
                    responses: Iterator[str | None] = remaining,
                    **kwargs: object,
                ) -> subprocess.CompletedProcess[str]:
                    output = next(responses)
                    if output is None:
                        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        stdout=json.dumps({
                            "subtype": "success",
                            "result": output,
                            "modelUsage": {"test-observed-model": {}},
                            "usage": {"input_tokens": 21, "output_tokens": 13},
                        }),
                        stderr="",
                    )

                journal = Path(tmp) / "journal.jsonl"
                with self.assertRaises(ProviderExecutionError):
                    run_benchmark(
                        cases=load_benchmark_cases(DATA_PATH)[:2],
                        provider=ClaudeCLIProvider(command_runner=external_process),
                        max_attempts=3,
                        journal_path=journal,
                        branch_order_policy="ordinary_first",
                    )
                records = [json.loads(line) for line in journal.read_text().splitlines()]
                self.assertEqual(len(records), 2)
                self.assertEqual(records[0]["status"], "case_completed")
                self.assertNotIn("partial_attempts", records[0])
                self.assertTrue(records[0]["case_result"]["controlled_accepted"])
                interrupted = records[1]
                self.assertEqual(interrupted["completed_cases"], 1)
                self.assertEqual(interrupted["failed_branch"], failed_branch)
                evidence = interrupted["partial_attempts"]
                self.assertEqual([entry["branch"] for entry in evidence], expected_branches)
                self.assertEqual(evidence[0]["attempt"]["raw_output"], invalid)
                self.assertEqual(evidence[0]["attempt"]["attempt_number"], 1)
                self.assertFalse(evidence[0]["attempt"]["validation"]["run_result"]["accepted"])
                for entry in evidence:
                    attempt = entry["attempt"]
                    self.assertEqual(attempt["observed_model"], "test-observed-model")
                    self.assertEqual(attempt["token_usage"], {"input_tokens": 21, "output_tokens": 13})
                    self.assertIn("EXPERIMENTAL_TASK", attempt["effective_prompt"])
                if failed_branch == "formal_feedback":
                    self.assertEqual(evidence[-1]["attempt"]["raw_output"], invalid + " trailing")
                    self.assertEqual(evidence[-1]["attempt"]["attempt_number"], 2)
                    self.assertIsNotNone(evidence[-1]["attempt"]["feedback_prompt"])

    def test_benchmark_alternates_branch_order_across_cases_and_records_order(self) -> None:
        call_feedbacks: list[tuple[str, bool]] = []

        class _AlwaysInvalidProvider:
            @property
            def source_label(self) -> str:
                return "real_llm_order_probe:test"

            @property
            def is_fixture(self) -> bool:
                return False

            @property
            def metadata(self) -> dict[str, object]:
                return {"provider_type": "order_probe"}

            def generate(
                self,
                case_id: str,
                prompt: str,
                attempt_number: int,
                feedback_prompt: str | None = None,
            ) -> str:
                return self.generate_with_metadata(
                    case_id=case_id,
                    prompt=prompt,
                    attempt_number=attempt_number,
                    feedback_prompt=feedback_prompt,
                ).text

            def generate_with_metadata(
                self,
                case_id: str,
                prompt: str,
                attempt_number: int,
                feedback_prompt: str | None = None,
            ) -> GenerationResult:
                if attempt_number > 1:
                    call_feedbacks.append((case_id, feedback_prompt is not None))
                return GenerationResult(
                    text="[INTENT] Invalido.\n[DECISION] Sem evidencia.\n[CONFIDENCE] HIGH",
                    observed_model="order-model",
                )

        cases = load_benchmark_cases(DATA_PATH)[:2]
        report = run_benchmark(
            cases=cases,
            provider=_AlwaysInvalidProvider(),
            max_attempts=2,
            branch_order_policy="alternate_by_case",
        )

        self.assertEqual(report.case_results[0].branch_order, ("ordinary_retry", "formal_feedback"))
        self.assertEqual(report.case_results[1].branch_order, ("formal_feedback", "ordinary_retry"))
        self.assertEqual(
            call_feedbacks,
            [
                (cases[0].case_id, False),
                (cases[0].case_id, True),
                (cases[1].case_id, True),
                (cases[1].case_id, False),
            ],
        )
        self.assertEqual(report.total_distinct_provider_invocations, 6)

        flipped = run_benchmark(
            cases=cases,
            provider=_AlwaysInvalidProvider(),
            max_attempts=2,
            branch_order_policy="alternate_by_case_formal_first",
        )
        self.assertEqual(
            flipped.case_results[0].branch_order,
            ("formal_feedback", "ordinary_retry"),
        )
        self.assertEqual(
            flipped.case_results[1].branch_order,
            ("ordinary_retry", "formal_feedback"),
        )


if __name__ == "__main__":
    unittest.main()
