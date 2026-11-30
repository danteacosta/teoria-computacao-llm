# Controle e Validacao Estrutural de Saidas de LLM com Automato Finito Deterministico

**Disciplina:** Teoria da Computacao (PPGI / IC - UFAL)  
**Autor:** Dante Costa  
**Professor:** Leandro Dias da Silva  

Este projeto implementa e avalia um **Automato Finito Deterministico (AFD)** explicito para validar e controlar o formato estrutural de respostas geradas por Modelos de Linguagem Grandes (LLMs). Quando uma resposta viola o contrato do protocolo `PROTOCOLO_DIAGNOSTICO_V1`, o programa identifica o estado exato da falha, os simbolos esperados e a linha correspondente, podendo acionar retentativas limitadas com diagnostico formal. O AFD decide apenas conformidade estrutural ($w \in L(M)$), nao veracidade factual.

## Entregas principais

- **Artigo curto:** [docs/artigo.pdf](docs/artigo.pdf) ([fonte em Markdown](docs/artigo.md))
- **Apresentacao (slides):** [docs/apresentacao.pdf](docs/apresentacao.pdf) ([versao interativa HTML](docs/apresentacao.html))
- **Codigo-fonte e testes:** [src/automato_llm/](src/automato_llm/) (Python 3.11+ puro, zero dependencias externas em runtime) e [tests/](tests/) (42 testes automatizados)
- **Resultados reproduziveis:** [results/](results/) (benchmark offline e baterias reais em 3 condicoes)
- **Decisoes arquiteturais:** [docs/decisoes.md](docs/decisoes.md)

## Teste rapido (sem conta nem chave de API)

Com Python 3.11+ na pasta deste repositorio:

```bash
PYTHONPATH=src python3 -m automato_llm.cli validate <<'EOF'
[INTENT] Conferir o formato de uma resposta.
[EVIDENCE] Ha uma linha de evidencia antes da decisao.
[DECISION] O formulario esta completo.
[CONFIDENCE] HIGH
EOF
```

O comando retorna `ACEITO` (codigo `0`). Remova a linha `[EVIDENCE]` e execute novamente: o AFD retorna `REJEITADO` (codigo `2`), apontando a linha 2 (`HAS_INTENT --(DECISION)--> REJECTED`) e o simbolo esperado (`EVIDENCE`).

## Modelo formal e arquitetura

O protocolo `PROTOCOLO_DIAGNOSTICO_V1` define a linguagem regular:

$$L(M) = \text{INTENT} \cdot \text{EVIDENCE}^+ \cdot \text{RISK}^* \cdot \text{DECISION} \cdot \text{CONFIDENCE}$$

Ele e reconhecido por um AFD total $M = (Q, \Sigma, \delta, q_0, F)$ com 7 estados (`START`, `HAS_INTENT`, `HAS_EVIDENCE`, `HAS_RISK`, `HAS_DECISION`, `ACCEPTED`, `REJECTED`), alfabeto de 6 simbolos (`INTENT`, `EVIDENCE`, `RISK`, `DECISION`, `CONFIDENCE`, `INVALID`) e 6 invariantes matematicas verificadas em tempo de construcao (totalidade de $\delta$, absorcao de `REJECTED`, alcancabilidade de `ACCEPTED`, entre outras).

![AFD do protocolo: 7 estados, 6 simbolos e 42 transicoes](docs/figuras/diagrama-principal.png)

O controle adotado e de **validacao posterior com retentativa limitada** (caixa-preta sobre texto completo, diferente de mascara de logits durante a decodificacao):

```mermaid
flowchart LR
    P["Prompt + Caso"] --> LLM["LLMProvider (Fixture, HTTP, Codex CLI ou Claude CLI)"]
    LLM --> T["Texto bruto"]
    T --> EX["Extrator linha a linha (extractor.py)"]
    EX --> S["Sequencia w em Sigma*"]
    S --> DFA["AFD total PROTOCOLO_DIAGNOSTICO_V1 (dfa.py)"]
    DFA -->|Aceito em ACCEPTED| OK["Saida aceita + rastro completo"]
    DFA -->|Rejeitado: ordinary_retry| ORD["Repete prompt original (sem diagnostico)"]
    DFA -->|Rejeitado: formal_feedback| FB["Envia diagnostico formal do AFD"]
    ORD --> LLM
    FB --> LLM
    DFA -->|Limite max_attempts| REJ["Rejeicao preservada (final_output = None)"]
```

## Resumo dos resultados

O benchmark compara tres condicoes pareadas sobre a mesma primeira resposta em cada caso (`single_shot`, `ordinary_retry` sem diagnostico e `formal_feedback` com diagnostico do AFD, `max_attempts = 3`, ordem de ramos balanceada). Execucoes de provedores distintos sao mantidas separadas e, em todos os testes com LLMs reais, `factual_evaluation_status = "not_evaluated"`.

| Experimento | Casos x Rep | Single-shot | Ordinary retry | Formal feedback | Chamadas fisicas | Retentativas |
|---|---:|---:|---:|---:|---:|---:|
| **Codex CLI (`gpt-6-astra`, codigo final)** | 20 x 3 = 60 | 60/60 (100.0%) | 60/60 (100.0%) | 60/60 (100.0%) | 60 | 0 |
| **Claude CLI (`claude-opus-5-5`, historico v2)** | 20 x 3 = 60 | 59/60 (98.3%) | 60/60 (100.0%) | 60/60 (100.0%) | 62 | 2 |
| **Fixtures offline (deterministico)** | 12 x 1 = 12 | 4/12 (33.3%) | 8/12 (66.7%) | 8/12 (66.7%) | 38 | 26 |

Principais conclusoes (detalhadas em [docs/artigo.pdf](docs/artigo.pdf)):
- Na bateria final em Codex (`results/final_revision_codex_2026-11-23/summary.json`), todos os 60 ensaios passaram na tentativa 1 (`0` retentativas), comprovando estabilidade ponta a ponta, mas sem acionar o caminho de recuperacao para diferenciar `formal_feedback` de `ordinary_retry`.
- Na bateria historica em Claude (`results/revised_v2_claude/summary.json`), a unica falha inicial (`adversarial-02-unknown-tag-smuggling`, 6 blocos `[DECISION]` consecutivos rejeitados na linha 9) foi recuperada na tentativa 2 por ambos os ramos, sem vantagem especifica do feedback formal nessa amostra.
- Nas fixtures offline (`results/offline_benchmark_results.json`), o caso `semantic-01-valid-structure-false-fact` (que afirma falsamente que $\{a^n b^n \mid n \ge 0\}$ e regular) e aceito estruturalmente, ilustrando na pratica a fronteira entre pertinencia sintatica a $L(M)$ e verdade semantica.

## Instalacao e uso

Requer Python 3.11 ou superior (sem dependencias de runtime):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 1. Inspecionar o AFD e suas 6 invariantes

```bash
automato-llm inspect-dfa
```

### 2. Executar testes e verificacoes estaticas

```bash
python3 -m unittest discover -s tests -v
python3 scripts/check_quality.py
```

Com as ferramentas de desenvolvimento instaladas (`pip install -e ".[dev]"`):

```bash
pytest
ruff check . --output-format concise
mypy src
```

### 3. Executar o benchmark offline (3 condicoes)

```bash
automato-llm benchmark \
  --dataset data/benchmark_cases.json \
  --max-attempts 3 \
  --branch-order alternate_by_case
```

### 4. Reproduzir bateria real de 3 condicoes via CLI

Requer sessao autenticada do provedor (`claude auth status` ou `codex login status`). O bloco abaixo executa os 6 lotes (3 repeticoes x 2 conjuntos) gravando em uma pasta nova e interrompendo na primeira falha:

```bash
(
coursework_run_dir="results/repro_claude_$(date +%Y%m%d_%H%M%S)"
for rep in 01 02 03; do
  order="alternate_by_case"
  if [ "$rep" = "02" ]; then order="alternate_by_case_formal_first"; fi
  for split in development new_cases; do
    dataset="data/benchmark_cases.json"
    if [ "$split" = "new_cases" ]; then dataset="data/evaluation_holdout_v2.json"; fi
    mkdir -p "${coursework_run_dir}/${split}/repetition_${rep}" || exit $?
    automato-llm benchmark \
      --provider claude \
      --dataset "$dataset" \
      --max-attempts 3 \
      --branch-order "$order" \
      --journal "${coursework_run_dir}/${split}/repetition_${rep}/case_journal.jsonl" \
      --output "${coursework_run_dir}/${split}/repetition_${rep}/benchmark_results.json" || exit $?
  done
done
)
```

Para usar Codex CLI, substitua `--provider claude` por `--provider codex --model gpt-6-astra`. Para API HTTP compativel com OpenAI (`--provider openai`, com HTTPS obrigatorio fora de localhost e redirecionamentos bloqueados), configure as variaveis descritas em [.env.example](.env.example).

## Estrutura do repositorio

- [src/automato_llm/dfa.py](src/automato_llm/dfa.py): motor formal de AFD total, 6 invariantes e rastro de transicoes.
- [src/automato_llm/protocol.py](src/automato_llm/protocol.py): definicao de `PROTOCOLO_DIAGNOSTICO_V1` e geracao Mermaid.
- [src/automato_llm/extractor.py](src/automato_llm/extractor.py): extrator deterministico linha a linha (texto -> $\Sigma^*$).
- [src/automato_llm/controller.py](src/automato_llm/controller.py): `UncontrolledRunner` e `AutomatonControlledRunner` (`formal_diagnostic` e `none`).
- [src/automato_llm/providers.py](src/automato_llm/providers.py): adaptadores `Fixture`, `OpenAI HTTP`, `Codex CLI` e `Claude CLI`.
- [src/automato_llm/benchmark.py](src/automato_llm/benchmark.py): benchmark pareado de 3 condicoes, balanceamento de ordem e journal JSONL.
- [src/automato_llm/cli.py](src/automato_llm/cli.py): interface de linha de comando (`inspect-dfa`, `validate`, `benchmark`).
- [data/](data/): 12 casos de desenvolvimento e 8 casos adicionais de avaliacao.
- [tests/](tests/): 42 testes unitarios, de integracao, seguranca e E2E por subprocesso.
- [docs/](docs/): artigo (`artigo.pdf` / `artigo.md`), slides (`apresentacao.pdf` / `apresentacao.html`), ADRs (`decisoes.md`) e figuras.
- [results/](results/): artefatos JSON das execucoes offline e reais.
