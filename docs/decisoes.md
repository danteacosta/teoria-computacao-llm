# Registro de Decisoes Arquiteturais (ADRs)

Resumo das principais escolhas tecnicas e metodologicas do projeto, suas alternativas e seus limites.

## ADR-0001: Automato Finito Deterministico (AFD) em vez de Rede de Petri ou LTL

- **Contexto:** Aplicar um formalismo de Teoria da Computacao ao controle estrutural de saidas de LLM em um protocolo sequencial com repeticao simples (`INTENT`, um ou mais `EVIDENCE`, zero ou mais `RISK`, `DECISION`, `CONFIDENCE`).
- **Decisao:** Adotar um **AFD total** de 7 estados com 6 invariantes verificadas em tempo de construcao ([dfa.py](../src/automato_llm/dfa.py), [protocol.py](../src/automato_llm/protocol.py)), decidindo pertinencia em tempo linear $O(|w|)$.
- **Alternativas descartadas:** Redes de Petri (adequadas a concorrencia multiagente, mas excessivas para uma unica resposta sequencial) e LTL/LTLf (nao exigida para o protocolo de blocos ordenados).
- **Limites:** Nao reconhece estruturas aninhadas arbitrarias (que exigiriam automato com pilha) nem sincronizacao concorrente.

## ADR-0002: Validacao posterior com retentativa limitada (em vez de mascara de logits)

- **Contexto:** Operar sobre LLMs acessados em caixa-preta (API HTTP ou CLI), sem acesso aos pesos locais nem aos *logits* do decodificador.
- **Decisao:** Implementar validacao posterior sobre o texto completo com retentativa limitada (`max_attempts`), preservando o rastro de transicoes e rejeicoes quando o limite e atingido.
- **Alternativa descartada:** Decodificacao restrita por mascara de logits (Willard e Louf, 2023), que bloqueia tokens invalidos durante a geracao mas requer acesso interno ao amostrador do modelo.
- **Limites:** Gera chamadas adicionais quando a tentativa 1 falha e pode encerrar rejeitado se o modelo nao convergir ate `max_attempts`.

## ADR-0003: Zero dependencias de execucao, fronteira `LLMProvider` e isolamento

- **Contexto:** Garantir execucao imediata em qualquer ambiente com Python 3.11+, proteger credenciais HTTP e impedir que CLIs de LLM acionem ferramentas ou acesso externo durante o benchmark.
- **Decisao:** Biblioteca padrao do Python em runtime e quatro provedores atras do protocolo `LLMProvider` ([providers.py](../src/automato_llm/providers.py)): `FixtureLLMProvider` (offline), `OpenAICompatibleProvider` (`https://` obrigatorio fora de localhost e `NoRedirectHandler` bloqueando redirecionamentos 3xx), `CodexCLIProvider` e `ClaudeCLIProvider` (executados em diretorio temporario vazio, sem ferramentas nem plugins, e sem vazar `stdout`/`stderr` em erros).

## ADR-0004: Benchmark pareado de 3 condicoes, separacao factual e journal por caso

- **Contexto:** Evitar confundir variancia amostral ou simples retentativa com efeito do diagnostico formal do AFD, evitar rotular respostas reais com anotacoes de fixtures e preservar evidencia em caso de falha de provedor no meio de um lote.
- **Decisao:**
  1. Compartilhar a tentativa 1 (`unc.attempts[0]`) entre `single_shot`, `ordinary_retry` (`feedback_policy="none"`) e `formal_feedback` (`feedback_policy="formal_diagnostic"`), mantendo retentativas isoladas e alternando a ordem dos ramos (`--branch-order`).
  2. Marcar `factual_evaluation_status = "not_evaluated"` para LLMs reais, separando conformidade estrutural de veracidade factual.
  3. Oferecer `--journal` em JSONL registrando cada caso concluido e preservando `partial_attempts` e `failed_branch` em interrupcoes tratadas (`ProviderExecutionError`).
