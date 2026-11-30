"""Command-line interface for inspecting the DFA, validating text, and running benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from automato_llm.benchmark import (
    BenchmarkReport,
    BranchOrderPolicy,
    load_benchmark_cases,
    run_benchmark,
    run_offline_benchmark,
)
from automato_llm.controller import validate_text_against_protocol
from automato_llm.protocol import (
    PROTOCOL_REGEX,
    build_diagnostic_protocol_dfa,
    render_dfa_mermaid,
)
from automato_llm.providers import (
    ClaudeCLIProvider,
    CodexCLIProvider,
    LLMProvider,
    OpenAICompatibleProvider,
    ProviderConfigurationError,
    ProviderExecutionError,
)

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "benchmark_cases.json"


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser with inspect-dfa, validate, and benchmark subcommands."""
    parser = argparse.ArgumentParser(
        prog="automato-llm",
        description="Validacao e controle estrutural de saidas de LLM por Automato Finito Deterministico.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect-dfa",
        help="Exibe a definicao formal (Q, Sigma, delta, q0, F), invariantes e diagrama Mermaid.",
    )
    inspect_parser.add_argument(
        "--include-trap-edges",
        action="store_true",
        help="Inclui todas as arestas explicitas para REJECTED no diagrama Mermaid.",
    )

    validate_parser = subparsers.add_parser(
        "validate",
        help="Valida um texto (arquivo ou stdin) e imprime o rastro passo a passo do AFD.",
    )
    validate_parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Caminho do arquivo de texto a validar. Se omitido, le de stdin.",
    )

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Executa a comparacao reproduzivel sem controle versus com controle por AFD.",
    )
    bench_parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Caminho do arquivo JSON com os casos sinteticos.",
    )
    bench_parser.add_argument(
        "--provider",
        choices=("fixture", "openai", "codex", "claude"),
        default="fixture",
        help=(
            "Provedor: 'fixture' (offline), 'openai' (HTTP via LLM_API_KEY), "
            "'codex' (codex exec) ou 'claude' (claude --safe-mode -p)."
        ),
    )
    bench_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Nome opcional do modelo para os provedores 'openai', 'codex' ou 'claude'.",
    )
    bench_parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Numero maximo de tentativas no modo controlado (padrao: 3).",
    )
    bench_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Caminho opcional para salvar o relatorio completo em JSON.",
    )
    bench_parser.add_argument(
        "--journal",
        type=Path,
        default=None,
        help="Caminho opcional para salvar um journal JSONL caso a caso durante a execucao.",
    )
    bench_parser.add_argument(
        "--branch-order",
        choices=(
            "alternate_by_case",
            "alternate_by_case_formal_first",
            "ordinary_first",
            "formal_first",
        ),
        default="alternate_by_case",
        help="Ordem dos ramos de retentativa (ordinary vs formal) para balanceamento temporal.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a POSIX exit code."""
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    if args.command == "inspect-dfa":
        return _cmd_inspect_dfa(include_trap_edges=args.include_trap_edges)
    if args.command == "validate":
        return _cmd_validate(file_path=args.file)
    if args.command == "benchmark":
        return _cmd_benchmark(
            dataset_path=args.dataset,
            provider_name=args.provider,
            model_name=args.model,
            max_attempts=args.max_attempts,
            output_path=args.output,
            journal_path=args.journal,
            branch_order_policy=args.branch_order,
        )
    return 1


def _cmd_inspect_dfa(include_trap_edges: bool) -> int:
    dfa = build_diagnostic_protocol_dfa()
    invariants = dfa.verify_invariants()

    print(f"Protocolo: {dfa.name}")
    print(f"Linguagem regular: L(M) = {PROTOCOL_REGEX}")
    print(f"Estados Q ({len(dfa.states)}): {', '.join(sorted(dfa.states))}")
    print(f"Alfabeto Sigma ({len(dfa.alphabet)}): {', '.join(sorted(dfa.alphabet))}")
    print(f"Estado inicial q0: {dfa.initial_state}")
    print(f"Estados finais F: {', '.join(sorted(dfa.accept_states))}")
    print(f"Estado absorvente de erro: {dfa.trap_state}")
    print("\nInvariantes formais verificadas:")
    for name, passed in invariants.items():
        print(f"  - {name}: {passed}")
    print("\nDiagrama Mermaid:")
    print(render_dfa_mermaid(dfa, include_trap_edges=include_trap_edges))
    return 0


def _cmd_validate(file_path: Path | None) -> int:
    raw_text = (
        file_path.read_text(encoding="utf-8")
        if file_path is not None
        else sys.stdin.read()
    )
    dfa = build_diagnostic_protocol_dfa()
    validation = validate_text_against_protocol(raw_text, dfa)

    verdict = "ACEITO" if validation.accepted else "REJEITADO"
    print(f"Veredito estrutural: {verdict}")
    print(f"Estado final: {validation.run_result.final_state}")
    print(f"Diagnostico: {validation.diagnostic}")
    print(
        "Nota: validade estrutural (pertencimento a L(M)) nao implica correcao factual ou semantica."
    )
    print("\nRastro de execucao:")
    if not validation.run_result.trace:
        print("  (nenhuma transicao executada)")
    for step in validation.run_result.trace:
        event = validation.events[step.step_index]
        status = "OK" if step.accepted_transition else "FALHA"
        print(
            f"  Passo {step.step_index + 1} [Linha {event.line_number}] ({status}): "
            f"{step.from_state} --({step.symbol})--> {step.to_state} | {step.reason}"
        )

    return 0 if validation.accepted else 2


def _cmd_benchmark(
    dataset_path: Path,
    provider_name: str,
    model_name: str | None,
    max_attempts: int,
    output_path: Path | None,
    journal_path: Path | None,
    branch_order_policy: BranchOrderPolicy,
) -> int:
    cases = load_benchmark_cases(dataset_path)
    if provider_name == "fixture":
        report = run_offline_benchmark(
            cases=cases,
            max_attempts=max_attempts,
            journal_path=journal_path,
            branch_order_policy=branch_order_policy,
        )
    else:
        provider: LLMProvider
        try:
            if provider_name == "openai":
                provider = OpenAICompatibleProvider.from_env(model_override=model_name)
            elif provider_name == "codex":
                provider = CodexCLIProvider(model=model_name)
            else:
                provider = ClaudeCLIProvider(model=model_name)
        except ProviderConfigurationError as exc:
            print(f"Erro de configuracao do provedor real: {exc}", file=sys.stderr)
            return 1
        try:
            report = run_benchmark(
                cases=cases,
                provider=provider,
                max_attempts=max_attempts,
                journal_path=journal_path,
                branch_order_policy=branch_order_policy,
            )
        except ProviderExecutionError as exc:
            print(f"Erro na execucao do provedor real: {exc}", file=sys.stderr)
            return 1

    _print_benchmark_summary(report)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nRelatorio JSON salvo em: {output_path}")
    return 0


def _print_benchmark_summary(report: BenchmarkReport) -> None:
    unc = report.uncontrolled_metrics
    ord_m = report.ordinary_retry_metrics
    ctl = report.controlled_metrics

    print(f"Protocolo: {report.protocol_name}")
    print(f"Mecanismo: {report.control_mechanism}")
    print(f"Ordem dos ramos: {report.branch_order_policy}")
    print(f"Origem dos dados: {report.execution_source}")
    print(
        f"Total de casos: {report.total_cases} | Limite de tentativas: {report.max_attempts} | "
        f"Chamadas fisicas distintas: {report.total_distinct_provider_invocations}"
    )
    print("\nResumo comparativo:")
    print(
        f"  Sem controle: aceitos={unc.accepted_count}/{report.total_cases} "
        f"({unc.acceptance_rate * 100:.1f}%), violacoes={unc.rejected_count}, "
        f"tentativas={unc.total_attempts} (media {unc.mean_attempts:.2f})"
    )
    print(
        f"  Retentativa simples (sem diagnostico): aceitos={ord_m.accepted_count}/{report.total_cases} "
        f"({ord_m.acceptance_rate * 100:.1f}%), rejeicoes preservadas={ord_m.rejected_count}, "
        f"recuperados={ord_m.recovered_after_retry_count}, "
        f"tentativas={ord_m.total_attempts} (media {ord_m.mean_attempts:.2f})"
    )
    print(
        f"  Com controle (AFD + diagnostico): aceitos={ctl.accepted_count}/{report.total_cases} "
        f"({ctl.acceptance_rate * 100:.1f}%), rejeicoes preservadas={ctl.rejected_count}, "
        f"recuperados={ctl.recovered_after_retry_count}, "
        f"tentativas={ctl.total_attempts} (media {ctl.mean_attempts:.2f})"
    )
    if report.structurally_accepted_but_factually_false_count is None:
        print(
            "  Avaliacao factual: nao avaliada automaticamente para saidas de LLM real "
            "(requer revisao humana)."
        )
    else:
        print(
            "  Alerta semantico (anotacao de fixture): casos estruturalmente aceitos porem "
            f"factualmente falsos = {report.structurally_accepted_but_factually_false_count}"
        )
    print("\nDetalhamento por caso:")
    for item in report.case_results:
        unc_flag = "ACEITO" if item.uncontrolled_accepted else "VIOLACAO"
        ctl_flag = "ACEITO" if item.controlled_accepted else "REJEITADO"
        if item.factual_evaluation_status == "not_evaluated":
            factual = "factual=NAO_AVALIADO"
        else:
            factual = "factual_fixture=OK" if item.factual_evaluation else "factual_fixture=FALSO"
        print(
            f"  - {item.case_id} [{item.category}] ({factual}): "
            f"sem_controle={unc_flag} ({item.uncontrolled_final_state}) | "
            f"com_controle={ctl_flag} em {item.controlled_attempts_used} tentativa(s) "
            f"({item.controlled_final_state})"
        )


if __name__ == "__main__":
    raise SystemExit(main())
