"""LLM provider abstraction isolating offline fixtures, HTTP APIs, and Codex CLI execution."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.client import HTTPMessage
from pathlib import Path
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_CODEX_TIMEOUT_SECONDS = 90.0
DEFAULT_CLAUDE_TIMEOUT_SECONDS = 90.0
LOCAL_HTTP_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})

CODEX_DISABLED_FEATURES: tuple[str, ...] = (
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "browser_use",
    "computer_use",
    "code_mode_host",
    "multi_agent",
    "hooks",
    "goals",
    "view_image",
    "sleep_tool",
)

PROTOCOL_SYSTEM_INSTRUCTION = (
    "Responda estritamente no protocolo PROTOCOLO_DIAGNOSTICO_V1, uma linha por bloco: "
    "[INTENT] ..., um ou mais [EVIDENCE] ..., zero ou mais [RISK] ..., "
    "[DECISION] ..., [CONFIDENCE] LOW|MEDIUM|HIGH. "
    "Nao inclua texto fora dos blocos. Nao execute comandos nem use ferramentas."
)


class ProviderConfigurationError(ValueError):
    """Raised when an LLM provider is misconfigured or violates transport security rules."""


class ProviderExecutionError(RuntimeError):
    """Raised when an LLM provider fails to produce a completion."""


@dataclass(frozen=True)
class GenerationResult:
    """Raw candidate text together with non-secret per-call model and token telemetry."""

    text: str
    requested_model: str | None = None
    observed_model: str | None = None
    observed_models: tuple[str, ...] = ()
    token_usage: dict[str, int] | None = None


class NoRedirectHandler(HTTPRedirectHandler):
    """Rejects all HTTP redirects so Authorization headers cannot leak across hosts or schemes."""

    def redirect_request(
        self,
        req: Request,
        fp: Any,
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> Request | None:
        """Abort on any 3xx redirect without forwarding credentials."""
        raise ProviderExecutionError(
            f"Redirecionamento HTTP {code} bloqueado por seguranca para proteger credenciais."
        )


def build_experimental_prompt(prompt: str, feedback_prompt: str | None = None) -> str:
    """Build the delimited experimental prompt shared across providers and evidence logs."""
    sections = [
        PROTOCOL_SYSTEM_INSTRUCTION,
        "<EXPERIMENTAL_TASK>",
        prompt.strip(),
        "</EXPERIMENTAL_TASK>",
    ]
    if feedback_prompt:
        sections.extend(
            [
                "<AUTOMATON_FEEDBACK>",
                feedback_prompt.strip(),
                "</AUTOMATON_FEEDBACK>",
            ]
        )
    return "\n".join(sections)


class LLMProvider(Protocol):
    """Strategy interface for generating candidate responses for a protocol prompt."""

    @property
    def source_label(self) -> str:
        """Identify whether responses come from offline fixtures or a real LLM."""

    @property
    def is_fixture(self) -> bool:
        """Return True only when outputs come from curated offline fixtures."""

    @property
    def metadata(self) -> dict[str, object]:
        """Return non-secret provider metadata for benchmark reproducibility."""

    def generate(
        self,
        case_id: str,
        prompt: str,
        attempt_number: int,
        feedback_prompt: str | None = None,
    ) -> str:
        """Produce raw text output for the given case and attempt number."""

    def generate_with_metadata(
        self,
        case_id: str,
        prompt: str,
        attempt_number: int,
        feedback_prompt: str | None = None,
    ) -> GenerationResult:
        """Produce raw text output along with resolved model and token usage metadata."""


class FixtureLLMProvider:
    """Deterministic offline provider backed by curated synthetic response sequences."""

    def __init__(self, responses_by_case: Mapping[str, Sequence[str]]) -> None:
        self._responses = {
            case_id: tuple(outputs) for case_id, outputs in responses_by_case.items()
        }

    @property
    def source_label(self) -> str:
        """Return explicit offline fixture source identifier."""
        return "fixture_offline"

    @property
    def is_fixture(self) -> bool:
        """Identify this provider as deterministic synthetic fixture data."""
        return True

    @property
    def metadata(self) -> dict[str, object]:
        """Return non-secret metadata describing the offline fixture provider."""
        return {
            "provider_type": "fixture_offline",
            "model": "synthetic_fixture",
            "source_label": self.source_label,
            "ignores_feedback_prompt": True,
        }

    def generate(
        self,
        case_id: str,
        prompt: str,
        attempt_number: int,
        feedback_prompt: str | None = None,
    ) -> str:
        """Return the deterministic fixture response for the given case and 1-based attempt."""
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
        """Return deterministic fixture text with synthetic model tag."""
        if case_id not in self._responses or not self._responses[case_id]:
            raise ProviderExecutionError(f"Nenhuma fixture configurada para o caso '{case_id}'.")
        outputs = self._responses[case_id]
        index = min(max(attempt_number - 1, 0), len(outputs) - 1)
        return GenerationResult(
            text=outputs[index],
            requested_model="synthetic_fixture",
            observed_model=None,
            token_usage=None,
        )


@dataclass(frozen=True)
class OpenAICompatibleProvider:
    """Real HTTP provider targeting an OpenAI-compatible Chat Completions endpoint."""

    api_key: str = field(repr=False)
    base_url: str = DEFAULT_OPENAI_BASE_URL
    model: str = DEFAULT_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    temperature: float = 0.0

    def __post_init__(self) -> None:
        if not self.api_key or not self.api_key.strip():
            raise ProviderConfigurationError(
                "Chave de API ausente. Defina LLM_API_KEY antes de usar o provedor real."
            )
        if self.timeout_seconds <= 0:
            raise ProviderConfigurationError("LLM_TIMEOUT_SECONDS deve ser maior que zero.")
        _validate_endpoint_url(self.base_url)

    @classmethod
    def from_env(cls, model_override: str | None = None) -> OpenAICompatibleProvider:
        """Build a real HTTP provider strictly from environment variables."""
        api_key = os.environ.get("LLM_API_KEY", "").strip()
        base_url = os.environ.get("LLM_BASE_URL", DEFAULT_OPENAI_BASE_URL).strip()
        model = (model_override or os.environ.get("LLM_MODEL", DEFAULT_MODEL)).strip()
        timeout_raw = os.environ.get("LLM_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)).strip()
        try:
            timeout_seconds = float(timeout_raw)
        except ValueError as exc:
            raise ProviderConfigurationError(
                f"LLM_TIMEOUT_SECONDS invalido: '{timeout_raw}'."
            ) from exc
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout_seconds=timeout_seconds,
        )

    @property
    def source_label(self) -> str:
        """Return explicit real-LLM source identifier."""
        return f"real_llm_http:{self.model}"

    @property
    def is_fixture(self) -> bool:
        """Return False because this provider queries a real HTTP endpoint."""
        return False

    @property
    def metadata(self) -> dict[str, object]:
        """Return non-secret HTTP provider configuration metadata."""
        return {
            "provider_type": "openai_compatible_http",
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "timeout_seconds": self.timeout_seconds,
            "redirects_allowed": False,
            "source_label": self.source_label,
        }

    def generate(
        self,
        case_id: str,
        prompt: str,
        attempt_number: int,
        feedback_prompt: str | None = None,
    ) -> str:
        """Send a Chat Completions request via stdlib urllib with redirects disabled."""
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
        """Send a Chat Completions request and return text, resolved model, and token usage."""
        messages = [
            {"role": "system", "content": PROTOCOL_SYSTEM_INSTRUCTION},
            {"role": "user", "content": f"<EXPERIMENTAL_TASK>\n{prompt.strip()}\n</EXPERIMENTAL_TASK>"},
        ]
        if feedback_prompt:
            messages.append(
                {
                    "role": "user",
                    "content": f"<AUTOMATON_FEEDBACK>\n{feedback_prompt.strip()}\n</AUTOMATON_FEEDBACK>",
                }
            )

        body = json.dumps(
            {
                "model": self.model,
                "temperature": self.temperature,
                "messages": messages,
            }
        ).encode("utf-8")

        request = Request(
            url=self.base_url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        opener = build_opener(NoRedirectHandler())
        try:
            with opener.open(request, timeout=self.timeout_seconds) as response:
                raw_payload = response.read().decode("utf-8")
        except ProviderExecutionError:
            raise
        except HTTPError as exc:
            raise ProviderExecutionError(
                f"Falha HTTP {exc.code} ao consultar o provedor LLM para '{case_id}'."
            ) from None
        except URLError as exc:
            raise ProviderExecutionError(
                f"Erro de rede ao consultar o provedor LLM para '{case_id}': {exc.reason}"
            ) from None

        try:
            parsed = json.loads(raw_payload)
            content = parsed["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise ProviderExecutionError(
                f"Resposta JSON inesperada do provedor LLM para '{case_id}'."
            ) from exc

        if not isinstance(content, str):
            raise ProviderExecutionError(
                f"Conteudo retornado pelo provedor LLM nao e texto para '{case_id}'."
            )

        raw_model = parsed.get("model")
        observed_model = (
            raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
        )
        token_usage = _normalize_usage_dict(parsed.get("usage"))
        return GenerationResult(
            text=content,
            requested_model=self.model,
            observed_model=observed_model,
            observed_models=(observed_model,) if observed_model else (),
            token_usage=token_usage,
        )


@dataclass(frozen=True)
class CodexCLIProvider:
    """Real LLM provider delegating generation to an isolated `codex exec` CLI session."""

    model: str | None = None
    timeout_seconds: float = DEFAULT_CODEX_TIMEOUT_SECONDS
    executable: str = "codex"
    command_runner: Callable[..., subprocess.CompletedProcess[str]] = field(
        default=subprocess.run,
        repr=False,
    )

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ProviderConfigurationError("timeout_seconds deve ser maior que zero.")
        if not self.executable.strip():
            raise ProviderConfigurationError("executable do Codex CLI nao pode ser vazio.")

    @property
    def source_label(self) -> str:
        """Return explicit real-LLM Codex CLI source identifier."""
        model_tag = self.model or "codex_default"
        return f"real_llm_codex_cli:{model_tag}"

    @property
    def is_fixture(self) -> bool:
        """Return False because this provider invokes a real LLM via Codex CLI."""
        return False

    @property
    def metadata(self) -> dict[str, object]:
        """Return non-secret metadata for the isolated Codex CLI provider."""
        return {
            "provider_type": "codex_cli",
            "executable": self.executable,
            "requested_model": self.model or "codex_default",
            "sandbox_mode": "read-only",
            "ephemeral": True,
            "ignore_user_config": True,
            "ignore_rules": True,
            "web_search": "disabled",
            "disabled_features": list(CODEX_DISABLED_FEATURES),
            "timeout_seconds": self.timeout_seconds,
            "source_label": self.source_label,
        }

    def generate(
        self,
        case_id: str,
        prompt: str,
        attempt_number: int,
        feedback_prompt: str | None = None,
    ) -> str:
        """Invoke `codex exec` and return only the final model response text."""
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
        """Invoke isolated `codex exec --json` and extract final text, model, and token usage."""
        effective_prompt = build_experimental_prompt(prompt, feedback_prompt)
        with tempfile.TemporaryDirectory(prefix="automato-llm-codex-") as tmp_dir:
            work_dir = Path(tmp_dir) / "workdir"
            work_dir.mkdir(parents=True, exist_ok=True)
            output_file = Path(tmp_dir) / "last_message.txt"

            cmd = [
                self.executable,
                "exec",
                "--ephemeral",
                "--ignore-user-config",
                "--ignore-rules",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "--color",
                "never",
                "--json",
                "-c",
                'web_search="disabled"',
                "-C",
                str(work_dir),
                "-o",
                str(output_file),
            ]
            for feature in CODEX_DISABLED_FEATURES:
                cmd.extend(["--disable", feature])
            if self.model:
                cmd.extend(["-m", self.model])
            cmd.append("-")

            try:
                completed = self.command_runner(
                    cmd,
                    input=effective_prompt,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                    cwd=str(work_dir),
                )
            except subprocess.TimeoutExpired:
                raise ProviderExecutionError(
                    f"Tempo limite de {self.timeout_seconds}s excedido no Codex CLI para '{case_id}'."
                ) from None
            except FileNotFoundError:
                raise ProviderExecutionError(
                    f"Executavel '{self.executable}' nao encontrado no PATH."
                ) from None

            if completed.returncode != 0:
                raise ProviderExecutionError(
                    f"Codex CLI retornou codigo {completed.returncode} para '{case_id}'."
                )

            resolved_model, token_usage, fallback_message = _parse_codex_jsonl_events(
                completed.stdout or ""
            )

            if output_file.exists():
                content = output_file.read_text(encoding="utf-8").strip()
            else:
                content = (fallback_message or "").strip()

            if not content:
                raise ProviderExecutionError(
                    f"Codex CLI nao retornou mensagem final para '{case_id}'."
                )
            return GenerationResult(
                text=content,
                requested_model=self.model,
                observed_model=resolved_model,
                observed_models=(resolved_model,) if resolved_model else (),
                token_usage=token_usage,
            )


@dataclass(frozen=True)
class ClaudeCLIProvider:
    """Real LLM provider delegating generation to an isolated, tool-free `claude -p` CLI session."""

    model: str | None = None
    timeout_seconds: float = DEFAULT_CLAUDE_TIMEOUT_SECONDS
    executable: str = "claude"
    command_runner: Callable[..., subprocess.CompletedProcess[str]] = field(
        default=subprocess.run,
        repr=False,
    )

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ProviderConfigurationError("timeout_seconds deve ser maior que zero.")
        if not self.executable.strip():
            raise ProviderConfigurationError("executable do Claude CLI nao pode ser vazio.")

    @property
    def source_label(self) -> str:
        """Return explicit real-LLM Claude CLI source identifier."""
        model_tag = self.model or "claude_default"
        return f"real_llm_claude_cli:{model_tag}"

    @property
    def is_fixture(self) -> bool:
        """Return False because this provider invokes a real LLM via Claude CLI."""
        return False

    @property
    def metadata(self) -> dict[str, object]:
        """Return non-secret metadata for the isolated Claude CLI provider."""
        return {
            "provider_type": "claude_cli",
            "executable": self.executable,
            "requested_model": self.model or "claude_default",
            "safe_mode": True,
            "tools_disabled": True,
            "strict_mcp_config": True,
            "no_session_persistence": True,
            "timeout_seconds": self.timeout_seconds,
            "source_label": self.source_label,
        }

    def generate(
        self,
        case_id: str,
        prompt: str,
        attempt_number: int,
        feedback_prompt: str | None = None,
    ) -> str:
        """Invoke `claude -p` and return only the final model response text."""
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
        """Invoke isolated `claude --safe-mode -p --output-format json` and parse result envelope."""
        task_sections = [
            "<EXPERIMENTAL_TASK>",
            prompt.strip(),
            "</EXPERIMENTAL_TASK>",
        ]
        if feedback_prompt:
            task_sections.extend(
                [
                    "<AUTOMATON_FEEDBACK>",
                    feedback_prompt.strip(),
                    "</AUTOMATON_FEEDBACK>",
                ]
            )
        task_stdin = "\n".join(task_sections)

        with tempfile.TemporaryDirectory(prefix="automato-llm-claude-") as tmp_dir:
            work_dir = Path(tmp_dir) / "workdir"
            work_dir.mkdir(parents=True, exist_ok=True)

            cmd = [
                self.executable,
                "--safe-mode",
                "-p",
                "--tools",
                "",
                "--strict-mcp-config",
                "--mcp-config",
                '{"mcpServers":{}}',
                "--no-session-persistence",
                "--output-format",
                "json",
                "--system-prompt",
                PROTOCOL_SYSTEM_INSTRUCTION,
            ]
            if self.model:
                cmd.extend(["--model", self.model])

            try:
                completed = self.command_runner(
                    cmd,
                    input=task_stdin,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                    cwd=str(work_dir),
                )
            except subprocess.TimeoutExpired:
                raise ProviderExecutionError(
                    f"Tempo limite de {self.timeout_seconds}s excedido no Claude CLI para '{case_id}'."
                ) from None
            except FileNotFoundError:
                raise ProviderExecutionError(
                    f"Executavel '{self.executable}' nao encontrado no PATH."
                ) from None

            if completed.returncode != 0:
                raise ProviderExecutionError(
                    f"Claude CLI retornou codigo {completed.returncode} para '{case_id}'."
                )

            try:
                envelope = json.loads((completed.stdout or "").strip())
            except json.JSONDecodeError:
                raise ProviderExecutionError(
                    f"Resposta JSON invalida do Claude CLI para '{case_id}'."
                ) from None

            if not isinstance(envelope, dict):
                raise ProviderExecutionError(
                    f"Envelope JSON inesperado do Claude CLI para '{case_id}'."
                )

            if envelope.get("is_error") is True or (
                "subtype" in envelope and envelope.get("subtype") != "success"
            ):
                raise ProviderExecutionError(
                    f"Claude CLI sinalizou erro na execucao para '{case_id}'."
                )

            raw_result = envelope.get("result")
            if not isinstance(raw_result, str) or not raw_result.strip():
                raise ProviderExecutionError(
                    f"Claude CLI nao retornou mensagem final em 'result' para '{case_id}'."
                )

            observed_model, observed_models = _extract_claude_model_usage(
                envelope.get("modelUsage")
            )
            token_usage = _normalize_usage_dict(envelope.get("usage"))
            return GenerationResult(
                text=raw_result.strip(),
                requested_model=self.model,
                observed_model=observed_model,
                observed_models=observed_models,
                token_usage=token_usage,
            )


def _extract_claude_model_usage(raw_model_usage: object) -> tuple[str | None, tuple[str, ...]]:
    if not isinstance(raw_model_usage, Mapping):
        return None, ()
    names: set[str] = set()
    for key, value in raw_model_usage.items():
        canonical: str | None = None
        if isinstance(value, Mapping):
            raw_canonical = value.get("canonicalModel")
            if isinstance(raw_canonical, str) and raw_canonical.strip():
                canonical = raw_canonical.strip()
        if canonical:
            names.add(canonical)
        elif isinstance(key, str) and key.strip():
            names.add(key.strip())
    ordered = tuple(sorted(names))
    single = ordered[0] if len(ordered) == 1 else None
    return single, ordered


def _parse_codex_jsonl_events(
    stdout_text: str,
) -> tuple[str | None, dict[str, int] | None, str | None]:
    resolved_model: str | None = None
    token_usage: dict[str, int] | None = None
    last_message: str | None = None

    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue

        model_candidate = _extract_model_from_event(event)
        if model_candidate:
            resolved_model = model_candidate

        usage_candidate = _extract_usage_from_event(event)
        if usage_candidate:
            token_usage = usage_candidate

        message_candidate = _extract_agent_message_from_event(event)
        if message_candidate:
            last_message = message_candidate

    return resolved_model, token_usage, last_message


def _extract_model_from_event(event: Mapping[str, Any]) -> str | None:
    direct = event.get("model")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    for key in ("session", "response", "payload", "turn"):
        nested = event.get(key)
        if isinstance(nested, Mapping):
            nested_model = nested.get("model")
            if isinstance(nested_model, str) and nested_model.strip():
                return nested_model.strip()
    return None


def _extract_usage_from_event(event: Mapping[str, Any]) -> dict[str, int] | None:
    direct = _normalize_usage_dict(event.get("usage"))
    if direct:
        return direct
    for key in ("response", "payload", "turn"):
        nested = event.get(key)
        if isinstance(nested, Mapping):
            nested_usage = _normalize_usage_dict(nested.get("usage"))
            if nested_usage:
                return nested_usage
    return None


def _extract_agent_message_from_event(event: Mapping[str, Any]) -> str | None:
    item = event.get("item")
    if isinstance(item, Mapping) and item.get("type") == "agent_message":
        text = item.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()
    if event.get("type") == "agent_message":
        text = event.get("text")
        if isinstance(text, str) and text.strip():
            return text.strip()
    return None


def _normalize_usage_dict(raw_usage: object) -> dict[str, int] | None:
    if not isinstance(raw_usage, Mapping):
        return None
    normalized = {
        str(key): value
        for key, value in raw_usage.items()
        if isinstance(value, int) and not isinstance(value, bool)
    }
    return normalized or None


def _validate_endpoint_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise ProviderConfigurationError(
            "LLM_BASE_URL deve usar esquema https:// (ou http:// apenas para localhost)."
        )
    hostname = (parsed.hostname or "").lower()
    if parsed.scheme == "http" and hostname not in LOCAL_HTTP_HOSTS:
        raise ProviderConfigurationError(
            "LLM_BASE_URL remoto exige https:// para proteger credenciais em transito."
        )
