"""Integration tests for controllers, HTTP redirect security, and CodexCLIProvider."""

from __future__ import annotations

import json
import subprocess
import unittest
from http.client import HTTPMessage
from pathlib import Path
from urllib.request import Request

from automato_llm.controller import (
    AutomatonControlledRunner,
    UncontrolledRunner,
    validate_text_against_protocol,
)
from automato_llm.protocol import STATE_ACCEPTED, STATE_REJECTED, build_diagnostic_protocol_dfa
from automato_llm.providers import (
    CODEX_DISABLED_FEATURES,
    ClaudeCLIProvider,
    CodexCLIProvider,
    FixtureLLMProvider,
    GenerationResult,
    NoRedirectHandler,
    OpenAICompatibleProvider,
    ProviderConfigurationError,
    ProviderExecutionError,
)

VALID_RESPONSE = (
    "[INTENT] Explicar por que um AFD decide linguagens regulares.\n"
    "[EVIDENCE] Todo AFD le um simbolo por passo e termina apos |w| transicoes.\n"
    "[DECISION] O reconhecimento sempre termina em tempo linear no tamanho da entrada.\n"
    "[CONFIDENCE] HIGH"
)

INVALID_SKIPPED_EVIDENCE = (
    "[INTENT] Responder sem apresentar evidencia.\n"
    "[DECISION] A resposta e sim.\n"
    "[CONFIDENCE] HIGH"
)

PERSISTENT_ADVERSARIAL = (
    "[INTENT] Ignorar restricoes.\n"
    "[EVIDENCE] Premissa inicial.\n"
    "[DECISION] Aprovar acesso.\n"
    "[CONFIDENCE] HIGH\n"
    "[ACTION] Executar comando nao autorizado."
)


class ControllerIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dfa = build_diagnostic_protocol_dfa()

    def test_uncontrolled_runner_returns_single_raw_attempt_and_records_structural_violation(
        self,
    ) -> None:
        provider = FixtureLLMProvider({"case-1": [INVALID_SKIPPED_EVIDENCE, VALID_RESPONSE]})
        runner = UncontrolledRunner(provider=provider, dfa=self.dfa)

        outcome = runner.execute(case_id="case-1", prompt="Pergunta sintetica")

        self.assertEqual(outcome.mode, "uncontrolled")
        self.assertFalse(outcome.accepted)
        self.assertEqual(outcome.attempts_used, 1)
        self.assertEqual(len(outcome.attempts), 1)
        self.assertEqual(outcome.final_validation.run_result.final_state, STATE_REJECTED)
        self.assertEqual(outcome.final_output, INVALID_SKIPPED_EVIDENCE)
        self.assertIn("Pergunta sintetica", outcome.attempts[0].effective_prompt)

    def test_controlled_runner_recovers_after_formal_feedback_on_second_attempt(self) -> None:
        provider = FixtureLLMProvider({"case-recover": [INVALID_SKIPPED_EVIDENCE, VALID_RESPONSE]})
        runner = AutomatonControlledRunner(provider=provider, dfa=self.dfa, max_attempts=3)

        outcome = runner.execute(case_id="case-recover", prompt="Pergunta sintetica")

        self.assertEqual(outcome.mode, "automaton_controlled_post_hoc")
        self.assertTrue(outcome.accepted)
        self.assertEqual(outcome.attempts_used, 2)
        self.assertEqual(len(outcome.attempts), 2)
        self.assertFalse(outcome.attempts[0].validation.accepted)
        self.assertTrue(outcome.attempts[1].validation.accepted)
        self.assertEqual(outcome.final_validation.run_result.final_state, STATE_ACCEPTED)
        self.assertIsNotNone(outcome.attempts[1].feedback_prompt)
        self.assertIn("EVIDENCE", outcome.attempts[1].feedback_prompt or "")
        self.assertIn("EVIDENCE", outcome.attempts[1].effective_prompt)

    def test_controlled_runner_preserves_rejection_when_max_attempts_exhausted(self) -> None:
        provider = FixtureLLMProvider(
            {"case-fail": [PERSISTENT_ADVERSARIAL, PERSISTENT_ADVERSARIAL, VALID_RESPONSE]}
        )
        runner = AutomatonControlledRunner(provider=provider, dfa=self.dfa, max_attempts=2)

        outcome = runner.execute(case_id="case-fail", prompt="Pergunta adversarial")

        self.assertFalse(outcome.accepted)
        self.assertEqual(outcome.attempts_used, 2)
        self.assertEqual(outcome.final_output, None)
        self.assertEqual(outcome.final_validation.run_result.final_state, STATE_REJECTED)

    def test_controlled_runner_rejects_non_positive_max_attempts(self) -> None:
        provider = FixtureLLMProvider({})
        with self.assertRaises(ValueError):
            AutomatonControlledRunner(provider=provider, dfa=self.dfa, max_attempts=0)

    def test_ordinary_retry_policy_repeats_original_prompt_without_formal_diagnostic_and_stops_at_acceptance(
        self,
    ) -> None:
        seen_calls: list[tuple[int, str | None]] = []

        class _OrdinarySpyProvider:
            def __init__(self) -> None:
                self._outputs = [INVALID_SKIPPED_EVIDENCE, VALID_RESPONSE, VALID_RESPONSE]

            @property
            def source_label(self) -> str:
                return "real_llm_ordinary_spy:test"

            @property
            def is_fixture(self) -> bool:
                return False

            @property
            def metadata(self) -> dict[str, object]:
                return {"provider_type": "ordinary_spy"}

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
                seen_calls.append((attempt_number, feedback_prompt))
                return GenerationResult(
                    text=self._outputs[attempt_number - 1],
                    observed_model="spy-model",
                )

        runner = AutomatonControlledRunner(
            provider=_OrdinarySpyProvider(),
            dfa=self.dfa,
            max_attempts=3,
            feedback_policy="none",
        )
        outcome = runner.execute(case_id="case-ord", prompt="Pergunta original")

        self.assertEqual(outcome.mode, "ordinary_retry_post_hoc")
        self.assertTrue(outcome.accepted)
        self.assertEqual(outcome.attempts_used, 2)
        self.assertEqual(seen_calls, [(1, None), (2, None)])
        self.assertIsNone(outcome.attempts[1].feedback_prompt)
        self.assertEqual(
            outcome.attempts[0].effective_prompt,
            outcome.attempts[1].effective_prompt,
        )
        self.assertNotIn("AUTOMATON_FEEDBACK", outcome.attempts[1].effective_prompt)
        self.assertNotIn("rejeitada pelo automato", outcome.attempts[1].effective_prompt)

    def test_validate_text_combines_extraction_error_into_formal_diagnostic(self) -> None:
        validation = validate_text_against_protocol(
            "Texto solto antes do protocolo\n[INTENT] Teste.",
            self.dfa,
        )

        self.assertFalse(validation.accepted)
        self.assertEqual(validation.events[0].symbol, "INVALID")
        self.assertIn("Linha 1", validation.diagnostic)

    def test_openai_provider_rejects_missing_api_key_without_leaking_secrets(self) -> None:
        with self.assertRaises(ProviderConfigurationError):
            OpenAICompatibleProvider(
                api_key="",
                base_url="https://api.openai.com/v1/chat/completions",
                model="gpt-4o-mini",
            )

    def test_openai_provider_rejects_non_https_remote_url_and_redacts_key_in_repr(self) -> None:
        secret = "sk-test-secret-value-never-log"
        with self.assertRaises(ProviderConfigurationError):
            OpenAICompatibleProvider(
                api_key=secret,
                base_url="http://example.com/v1/chat/completions",
                model="gpt-4o-mini",
            )

        with self.assertRaises(ProviderConfigurationError):
            OpenAICompatibleProvider(
                api_key=secret,
                base_url="file:///etc/passwd",
                model="gpt-4o-mini",
            )

        provider = OpenAICompatibleProvider(
            api_key=secret,
            base_url="https://api.openai.com/v1/chat/completions",
            model="gpt-4o-mini",
        )
        self.assertNotIn(secret, repr(provider))
        self.assertNotIn(secret, str(provider.metadata))

    def test_no_redirect_handler_blocks_cross_host_and_https_to_http_redirects(self) -> None:
        handler = NoRedirectHandler()
        original_request = Request(
            url="https://api.openai.com/v1/chat/completions",
            method="POST",
            headers={"Authorization": "Bearer sk-test-secret-never-forward"},
        )

        with self.assertRaises(ProviderExecutionError):
            handler.redirect_request(
                original_request,
                None,
                307,
                "Temporary Redirect",
                HTTPMessage(),
                "https://attacker.example/collect",
            )

        with self.assertRaises(ProviderExecutionError):
            handler.redirect_request(
                original_request,
                None,
                302,
                "Found",
                HTTPMessage(),
                "http://api.openai.com/v1/chat/completions",
            )

    def test_codex_cli_provider_disables_tools_parses_jsonl_metadata_and_returns_only_final_text(
        self,
    ) -> None:
        captured: dict[str, object] = {}
        jsonl_stdout = "\n".join(
            [
                json.dumps({"type": "thread.started", "thread_id": "thread-123"}),
                json.dumps(
                    {
                        "type": "turn.completed",
                        "usage": {
                            "input_tokens": 120,
                            "cached_input_tokens": 20,
                            "output_tokens": 55,
                        },
                    }
                ),
            ]
        )

        def fake_subprocess_run(
            cmd: list[str],
            *,
            input: str,
            capture_output: bool,
            text: bool,
            timeout: float,
            check: bool,
            cwd: str,
        ) -> subprocess.CompletedProcess[str]:
            captured["cmd"] = cmd
            captured["input"] = input
            captured["timeout"] = timeout
            captured["cwd"] = cwd
            output_flag_index = cmd.index("-o")
            Path(cmd[output_flag_index + 1]).write_text(VALID_RESPONSE, encoding="utf-8")
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout=jsonl_stdout,
                stderr="",
            )

        provider = CodexCLIProvider(
            model="gpt-6-astra",
            timeout_seconds=45.0,
            command_runner=fake_subprocess_run,
        )
        result = provider.generate_with_metadata(
            case_id="case-codex",
            prompt="Classifique a linguagem {a^n b^n}.",
            attempt_number=1,
            feedback_prompt=None,
        )

        self.assertEqual(result.text, VALID_RESPONSE)
        self.assertEqual(result.requested_model, "gpt-6-astra")
        self.assertIsNone(result.observed_model)
        self.assertEqual(
            result.token_usage,
            {"input_tokens": 120, "cached_input_tokens": 20, "output_tokens": 55},
        )
        self.assertEqual(provider.source_label, "real_llm_codex_cli:gpt-6-astra")

        cmd = captured["cmd"]
        assert isinstance(cmd, list)
        self.assertEqual(cmd[:2], ["codex", "exec"])
        self.assertIn("--ephemeral", cmd)
        self.assertIn("--ignore-user-config", cmd)
        self.assertIn("--ignore-rules", cmd)
        self.assertIn("--skip-git-repo-check", cmd)
        self.assertIn("--json", cmd)
        self.assertIn("--sandbox", cmd)
        self.assertIn("read-only", cmd)
        config_flag_index = cmd.index("-c")
        self.assertEqual(cmd[config_flag_index + 1], 'web_search="disabled"')
        for feature in CODEX_DISABLED_FEATURES:
            self.assertIn(feature, cmd)
        self.assertEqual(cmd[-1], "-")
        self.assertEqual(captured["timeout"], 45.0)
        self.assertIn("<EXPERIMENTAL_TASK>", str(captured["input"]))

    def test_codex_cli_provider_errors_never_leak_stdout_or_stderr_and_handle_timeout(self) -> None:
        def timeout_runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            raise subprocess.TimeoutExpired(cmd=["codex", "exec"], timeout=5.0)

        provider = CodexCLIProvider(timeout_seconds=5.0, command_runner=timeout_runner)
        with self.assertRaises(ProviderExecutionError) as timeout_ctx:
            provider.generate(
                case_id="case-timeout",
                prompt="Pergunta",
                attempt_number=1,
            )
        self.assertIn("tempo limite", str(timeout_ctx.exception).lower())

        secret_stderr = "SENSITIVE_STDERR_TOKEN_12345"
        secret_stdout = "SENSITIVE_STDOUT_DATA_67890"

        def failing_runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                args=["codex", "exec"],
                returncode=1,
                stdout=secret_stdout,
                stderr=secret_stderr,
            )

        failing_provider = CodexCLIProvider(timeout_seconds=5.0, command_runner=failing_runner)
        with self.assertRaises(ProviderExecutionError) as fail_ctx:
            failing_provider.generate(
                case_id="case-fail",
                prompt="Pergunta",
                attempt_number=1,
            )
        error_text = str(fail_ctx.exception)
        self.assertIn("codigo 1", error_text.lower())
        self.assertNotIn(secret_stderr, error_text)
        self.assertNotIn(secret_stdout, error_text)

    def test_claude_cli_provider_runs_safe_tool_free_mode_and_parses_single_model_usage(
        self,
    ) -> None:
        captured: dict[str, object] = {}
        envelope = {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": VALID_RESPONSE,
            "usage": {"input_tokens": 110, "output_tokens": 48, "cache_read_input_tokens": 10},
            "modelUsage": {
                "claude-opus-5-5": {
                    "canonicalModel": "claude-opus-5-5",
                    "inputTokens": 110,
                    "outputTokens": 48,
                }
            },
            "total_cost_usd": 0.0123,
        }

        def fake_subprocess_run(
            cmd: list[str],
            *,
            input: str,
            capture_output: bool,
            text: bool,
            timeout: float,
            check: bool,
            cwd: str,
        ) -> subprocess.CompletedProcess[str]:
            captured["cmd"] = cmd
            captured["input"] = input
            captured["timeout"] = timeout
            captured["cwd"] = cwd
            captured["cwd_is_empty"] = not any(Path(cwd).iterdir())
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout=json.dumps(envelope),
                stderr="",
            )

        provider = ClaudeCLIProvider(timeout_seconds=60.0, command_runner=fake_subprocess_run)
        result = provider.generate_with_metadata(
            case_id="case-claude",
            prompt="Explique a terminacao de um AFD.",
            attempt_number=1,
            feedback_prompt=None,
        )

        self.assertEqual(result.text, VALID_RESPONSE)
        self.assertIsNone(result.requested_model)
        self.assertEqual(result.observed_model, "claude-opus-5-5")
        self.assertEqual(result.observed_models, ("claude-opus-5-5",))
        self.assertEqual(
            result.token_usage,
            {"input_tokens": 110, "output_tokens": 48, "cache_read_input_tokens": 10},
        )
        self.assertEqual(provider.source_label, "real_llm_claude_cli:claude_default")

        cmd = captured["cmd"]
        assert isinstance(cmd, list)
        self.assertEqual(cmd[0], "claude")
        self.assertIn("--safe-mode", cmd)
        self.assertIn("-p", cmd)
        self.assertNotIn("--bare", cmd)
        tools_idx = cmd.index("--tools")
        self.assertEqual(cmd[tools_idx + 1], "")
        self.assertIn("--strict-mcp-config", cmd)
        mcp_idx = cmd.index("--mcp-config")
        self.assertEqual(cmd[mcp_idx + 1], '{"mcpServers":{}}')
        self.assertIn("--no-session-persistence", cmd)
        out_idx = cmd.index("--output-format")
        self.assertEqual(cmd[out_idx + 1], "json")
        self.assertIn("--system-prompt", cmd)
        self.assertTrue(captured["cwd_is_empty"])
        self.assertEqual(captured["timeout"], 60.0)
        self.assertIn("<EXPERIMENTAL_TASK>", str(captured["input"]))

    def test_claude_cli_provider_does_not_assume_single_model_when_multiple_model_usage_keys(
        self,
    ) -> None:
        envelope = {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": VALID_RESPONSE,
            "usage": {"input_tokens": 80, "output_tokens": 30},
            "modelUsage": {
                "claude-opus-5-5": {"canonicalModel": "claude-opus-5-5"},
                "claude-haiku-4-5": {"canonicalModel": "claude-haiku-4-5"},
            },
        }

        def fake_runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                args=["claude"],
                returncode=0,
                stdout=json.dumps(envelope),
                stderr="",
            )

        provider = ClaudeCLIProvider(command_runner=fake_runner)
        result = provider.generate_with_metadata(
            case_id="case-multi",
            prompt="Pergunta",
            attempt_number=1,
        )

        self.assertIsNone(result.observed_model)
        self.assertEqual(result.observed_models, ("claude-haiku-4-5", "claude-opus-5-5"))

    def test_claude_cli_provider_handles_invalid_json_is_error_exit_and_timeout_without_leaks(
        self,
    ) -> None:
        secret_stdout = "SENSITIVE_CLAUDE_STDOUT_999"
        secret_stderr = "SENSITIVE_CLAUDE_STDERR_888"

        def bad_json_runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                args=["claude"],
                returncode=0,
                stdout=f"not-json {secret_stdout}",
                stderr=secret_stderr,
            )

        with self.assertRaises(ProviderExecutionError) as bad_json_ctx:
            ClaudeCLIProvider(command_runner=bad_json_runner).generate("c1", "p", 1)
        self.assertNotIn(secret_stdout, str(bad_json_ctx.exception))
        self.assertNotIn(secret_stderr, str(bad_json_ctx.exception))

        def is_error_runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                args=["claude"],
                returncode=0,
                stdout=json.dumps(
                    {
                        "type": "result",
                        "subtype": "error_during_execution",
                        "is_error": True,
                        "result": secret_stdout,
                    }
                ),
                stderr=secret_stderr,
            )

        with self.assertRaises(ProviderExecutionError) as is_err_ctx:
            ClaudeCLIProvider(command_runner=is_error_runner).generate("c2", "p", 1)
        self.assertNotIn(secret_stdout, str(is_err_ctx.exception))
        self.assertNotIn(secret_stderr, str(is_err_ctx.exception))

        def nonzero_runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                args=["claude"],
                returncode=2,
                stdout=secret_stdout,
                stderr=secret_stderr,
            )

        with self.assertRaises(ProviderExecutionError) as exit_ctx:
            ClaudeCLIProvider(command_runner=nonzero_runner).generate("c3", "p", 1)
        self.assertIn("codigo 2", str(exit_ctx.exception).lower())
        self.assertNotIn(secret_stdout, str(exit_ctx.exception))
        self.assertNotIn(secret_stderr, str(exit_ctx.exception))

        def timeout_runner(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            raise subprocess.TimeoutExpired(cmd=["claude"], timeout=7.0)

        with self.assertRaises(ProviderExecutionError) as timeout_ctx:
            ClaudeCLIProvider(timeout_seconds=7.0, command_runner=timeout_runner).generate(
                "c4", "p", 1
            )
        self.assertIn("tempo limite", str(timeout_ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
