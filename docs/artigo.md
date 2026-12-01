# Controle e Validação Estrutural de Saídas de Modelos de Linguagem com Autômato Finito Determinístico

**Autor:** Dante Costa  
**Instituição:** Instituto de Computação (IC), Universidade Federal de Alagoas (UFAL), Programa de Pós-Graduação em Informática (PPGI)  
**Disciplina:** Teoria da Computação (Prof. Dr. Leandro Dias da Silva)  
**Data:** Dezembro de 2026  

---

## Resumo

Modelos de Linguagem Grandes (LLMs) geram texto de forma probabilística e podem violar contratos estruturais especificados apenas em linguagem natural, omitindo etapas obrigatórias, repetindo seções únicas ou inserindo texto fora do formato acordado. Este artigo apresenta um protótipo executável em Python puro que formaliza um protocolo diagnóstico de resposta (`PROTOCOLO_DIAGNOSTICO_V1`) como a linguagem regular $L(M) = \text{INTENT} \cdot \text{EVIDENCE}^+ \cdot \text{RISK}^* \cdot \text{DECISION} \cdot \text{CONFIDENCE}$, decidida por um Autômato Finito Determinístico (AFD) total de 7 estados e 6 símbolos com verificação automática de 6 invariantes formais. Sobre esse reconhecedor, implementamos um controlador de validação posterior com retentativa limitada e um benchmark pareado de três condições (`single_shot`, `ordinary_retry` sem diagnóstico e `formal_feedback` com diagnóstico exato do AFD). Avaliamos o sistema em 42 testes automatizados, em fixtures determinísticas offline (12 casos) e em duas baterias reais mantidas estritamente separadas: 60 execuções via Codex CLI (`gpt-6-astra`, `60/60` na tentativa 1, 0 retentativas) e 60 execuções históricas via Claude CLI (`claude-opus-5-5`, `59/60` para `60/60`, 1 caso recuperado na tentativa 2 por ambos os ramos). Os resultados comprovam a solidez operacional do reconhecedor em tempo linear $O(|w|)$ e evidenciam com rigor a fronteira teórica do formalismo: o AFD garante pertinência estrutural a $L(M)$, mas não decide veracidade factual.

**Palavras-chave:** Teoria da Computação, Autômato Finito Determinístico, Linguagens Regulares, Modelos de Linguagem Grandes, Validação Estrutural.

---

## 1. Introdução

O uso prático de Modelos de Linguagem Grandes (LLMs) em fluxos de diagnóstico, auditoria e suporte à decisão depende frequentemente de saídas estruturadas em etapas previsíveis. Entretanto, como LLMs produzem texto token a token por amostragem probabilística, instruções informais no *prompt* não oferecem garantia formal de conformidade: o modelo pode suprimir justificativas obrigatórias, duplicar conclusões ou acrescentar blocos não autorizados.

Na interseção entre Teoria da Computação e sistemas baseados em LLMs, existem duas estratégias principais para impor conformidade a uma linguagem regular:

1. **Decodificação restrita por máscara de logits (*constrained decoding*):** descrita por Willard e Louf (2023), compila expressões regulares em máquinas de estados finitos integradas ao amostrador do modelo, zerando a probabilidade de tokens inválidos durante a geração. Embora eficiente, exige acesso interno aos pesos ou aos *logits* do gerador.
2. **Validação posterior com retentativa limitada (*post-hoc validation*):** trata o LLM como caixa-preta (acessado via API HTTP ou CLI), converte o texto gerado em uma cadeia de símbolos discretos, submete a cadeia a um reconhecedor formal e, em caso de rejeição, pode solicitar novas tentativas até um limite fixo (`max_attempts`).

Este trabalho adota a segunda abordagem e investiga como um **Autômato Finito Determinístico (AFD)** explícito, construído diretamente segundo a definição clássica de Sipser (2012), pode validar e controlar respostas de LLMs com rastreabilidade completa, zero dependências externas em tempo de execução e avaliação experimental pareada que separa o efeito da simples retentativa do efeito do diagnóstico formal.

---

## 2. Definição Formal do Modelo

Seguindo Sipser (2012), um Autômato Finito Determinístico é definido pela quíntupla $M = (Q, \Sigma, \delta, q_0, F)$. Para o protocolo `PROTOCOLO_DIAGNOSTICO_V1`, modelamos uma resposta diagnóstica como uma sequência ordenada de blocos rotulados por linha: uma intenção (`INTENT`), uma ou mais evidências (`EVIDENCE`), zero ou mais riscos (`RISK`), exatamente uma decisão (`DECISION`) e um nível de confiança (`CONFIDENCE`) restrito a `{LOW, MEDIUM, HIGH}`.

A linguagem regular reconhecida é:

$$L(M) = \{\text{INTENT}\} \cdot \{\text{EVIDENCE}\}^+ \cdot \{\text{RISK}\}^* \cdot \{\text{DECISION}\} \cdot \{\text{CONFIDENCE}\}$$

A quíntupla concreta implementada em `src/automato_llm/protocol.py` e `src/automato_llm/dfa.py` é:

- **$Q$ (7 estados):** $\{\text{START}, \text{HAS\_INTENT}, \text{HAS\_EVIDENCE}, \text{HAS\_RISK}, \text{HAS\_DECISION}, \text{ACCEPTED}, \text{REJECTED}\}$.
- **$\Sigma$ (6 símbolos):** $\{\text{INTENT}, \text{EVIDENCE}, \text{RISK}, \text{DECISION}, \text{CONFIDENCE}, \text{INVALID}\}$.
- **$q_0$ (estado inicial):** $\text{START} \in Q$.
- **$F$ (estados de aceitação):** $\{\text{ACCEPTED}\} \subseteq Q$.
- **$\delta: Q \times \Sigma \to Q$ (função de transição total):** definida para todos os $7 \times 6 = 42$ pares estado-símbolo. Apenas 8 transições avançam ou mantêm o protocolo válido; os outros 34 pares conduzem ao estado absorvente `REJECTED`.

| Estado $q$ | `INTENT` | `EVIDENCE` | `RISK` | `DECISION` | `CONFIDENCE` | `INVALID` |
|---|---|---|---|---|---|---|
| `START` | `HAS_INTENT` | `REJECTED` | `REJECTED` | `REJECTED` | `REJECTED` | `REJECTED` |
| `HAS_INTENT` | `REJECTED` | `HAS_EVIDENCE` | `REJECTED` | `REJECTED` | `REJECTED` | `REJECTED` |
| `HAS_EVIDENCE` | `REJECTED` | `HAS_EVIDENCE` | `HAS_RISK` | `HAS_DECISION` | `REJECTED` | `REJECTED` |
| `HAS_RISK` | `REJECTED` | `REJECTED` | `HAS_RISK` | `HAS_DECISION` | `REJECTED` | `REJECTED` |
| `HAS_DECISION` | `REJECTED` | `REJECTED` | `REJECTED` | `REJECTED` | `ACCEPTED` | `REJECTED` |
| `ACCEPTED` | `REJECTED` | `REJECTED` | `REJECTED` | `REJECTED` | `REJECTED` | `REJECTED` |
| `REJECTED` | `REJECTED` | `REJECTED` | `REJECTED` | `REJECTED` | `REJECTED` | `REJECTED` |

![Diagrama do AFD com 7 estados, 6 símbolos e 42 transições](figuras/diagrama-principal.png)

### 2.1. Invariantes Estruturais e Complexidade

Ao instanciar `DeterministicFiniteAutomaton`, o construtor executa automaticamente `verify_invariants()`, rejeitando com `AutomatonDefinitionError` qualquer especificação que viole uma das 6 propriedades:

1. $q_0 \in Q$ (`initial_state_in_states`);
2. $F \subseteq Q$ (`accept_states_subset_of_states`);
3. $\text{REJECTED} \in Q \setminus F$ (`trap_state_in_states`);
4. $\delta$ é total sobre $Q \times \Sigma$ e fechada em $Q$ (`transition_function_is_total`);
5. $\forall a \in \Sigma,\; \delta(\text{REJECTED}, a) = \text{REJECTED}$ (`trap_state_is_absorbing`);
6. Todos os estados de $F$ são alcançáveis a partir de $q_0$ via busca em largura (`accept_states_reachable_from_initial`).

Como cada símbolo da cadeia extraída $w \in \Sigma^*$ dispara exatamente uma consulta em tabela de dispersão sobre $\delta$, o reconhecimento decide pertinência a $L(M)$ em tempo linear $O(|w|)$ e espaço $O(|w|)$ para o rastro completo (ou $O(1)$ de memória de estado se apenas o veredito for necessário).

---

## 3. Arquitetura e Implementação

O sistema foi implementado em **Python 3.11+ puro** (biblioteca padrão, sem dependências externas em runtime), organizado em módulos desacoplados sob `src/automato_llm/`:

- **Extração determinística (`extractor.py`):** percorre o texto bruto linha a linha, ignora linhas vazias preservando a numeração original e exige o padrão `^\[([A-Z_]+)\]\s*(.*)$`. Qualquer texto solto fora de blocos, rótulo desconhecido (como `[ACTION]`), conteúdo vazio ou valor de `[CONFIDENCE]` fora de `{LOW, MEDIUM, HIGH}` é mapeado para o símbolo `INVALID` com mensagem de erro e número de linha.
- **Motor formal e protocolo (`dfa.py`, `protocol.py`):** executa a cadeia extraída passo a passo, distinguindo três causas de rejeição: `EMPTY_SEQUENCE`, `INVALID_TRANSITION` (com ponto exato da primeira entrada em `REJECTED`) e `INCOMPLETE_SEQUENCE` (término em estado não final sem entrar em `REJECTED`).
- **Controladores (`controller.py`):** `UncontrolledRunner` audita a primeira resposta sem retentativa; `AutomatonControlledRunner` aplica retentativa limitada (`max_attempts`) sob duas políticas configuráveis (`feedback_policy="none"` para repetição simples do prompt original, ou `feedback_policy="formal_diagnostic"` para envio do diagnóstico do AFD contendo linha, estado e símbolos válidos esperados). Se o limite se esgota, o controlador preserva a rejeição (`final_output = None`).
- **Fronteira de provedores (`providers.py`):** o protocolo `LLMProvider` isola quatro adaptadores: `FixtureLLMProvider` (offline determinístico), `OpenAICompatibleProvider` (API HTTP com exigência de `https://` fora de localhost, ocultação de chave em `repr` e `NoRedirectHandler` bloqueando redirecionamentos 3xx), `CodexCLIProvider` e `ClaudeCLIProvider` (ambos executados em diretório temporário vazio, sem ferramentas, plugins ou busca web, e sem vazar `stdout`/`stderr` em erros).
- **Benchmark e CLI (`benchmark.py`, `cli.py`):** oferece os subcomandos `inspect-dfa`, `validate` e `benchmark`, com suporte a balanceamento de ordem entre ramos (`--branch-order`) e persistência incremental caso a caso em JSONL (`--journal`), preservando inclusive `partial_attempts` em caso de falha do provedor no meio de um caso.

---

## 4. Desenho Experimental

Um risco recorrente ao avaliar sistemas com retentativa guiada por verificador é confundir o ganho trazido pelo diagnóstico formal com o ganho de simplesmente gerar uma nova amostra quando a primeira falha. Para controlar esse viés, o benchmark (`benchmark.py`) executa um **desenho pareado de três braços** sobre os mesmos casos e com o mesmo teto `max_attempts = 3`:

1. **`single_shot` (sem controle):** avalia apenas a tentativa 1.
2. **`ordinary_retry` (retentativa simples):** reutiliza exatamente a tentativa 1; se rejeitada, repete o prompt original sem informar o motivo da falha.
3. **`formal_feedback` (AFD + diagnóstico):** reutiliza exatamente a tentativa 1; se rejeitada, envia o diagnóstico formal do AFD para a tentativa seguinte (regeneração sem estado contendo prompt original + diagnóstico).

Quatro cuidados metodológicos garantem comparabilidade justa: (i) os três braços compartilham a mesma tentativa 1, eliminando variância amostral inicial; (ii) as retentativas dos dois braços nunca são compartilhadas entre si; (iii) a ordem de execução entre `ordinary_retry` e `formal_feedback` alterna caso a caso (`alternate_by_case` nas repetições 1 e 3) e inverte a paridade na repetição 2 (`alternate_by_case_formal_first`); e (iv) para qualquer LLM real, o sistema grava `factual_evaluation_status = "not_evaluated"` e `factual_evaluation = null`, impedindo que anotações de fixtures sintéticas sejam atribuídas a respostas reais.

Foram utilizados dois conjuntos sintéticos: 12 casos de desenvolvimento (`data/benchmark_cases.json`, cobrindo casos válidos, inválidos recuperáveis, truncados, adversariais e um contraexemplo semântico) e 8 casos adicionais (`data/evaluation_holdout_v2.json`), cada um executado em 3 repetições (60 avaliações por bateria real).

---

## 5. Resultados e Discussão

A tabela abaixo resume as três coortes avaliadas, mantidas estritamente separadas por utilizarem provedores ou naturezas distintas (nunca somadas nem comparadas causalmente entre si):

| Coorte | Casos x Rep | Single-shot | Ordinary retry | Formal feedback | Chamadas físicas | Retentativas |
|---|---:|---:|---:|---:|---:|---:|
| **Codex CLI (`gpt-6-astra`, código final)** | 20 x 3 = 60 | 60/60 (100,0%) | 60/60 (100,0%) | 60/60 (100,0%) | 60 | 0 |
| **Claude CLI (`claude-opus-5-5`, histórico v2)** | 20 x 3 = 60 | 59/60 (98,3%) | 60/60 (100,0%) | 60/60 (100,0%) | 62 | 2 |
| **Fixtures offline (determinístico)** | 12 x 1 = 12 | 4/12 (33,3%) | 8/12 (66,7%) | 8/12 (66,7%) | 38 | 26 |

### 5.1. Bateria Real Final (Codex CLI, 60 chamadas)

Executada sobre o código final entregue (`results/final_revision_codex_2026-11-23/summary.json`), todos os 6 lotes (36 avaliações em desenvolvimento e 24 nos casos adicionais) concluíram sem erros operacionais, com `20/20` casos aceitos nas três repetições (`pass^3`). Como a CLI do Codex não informa o modelo observado por chamada no JSONL, os artefatos registram explicitamente `requested_model = "gpt-6-astra"` e `observed_models = []`.

**Leitura honesta:** como todas as 60 primeiras respostas obedeceram ao protocolo (`0` retentativas ativadas), essa bateria comprova integridade operacional de ponta a ponta, mas **não permite medir vantagem do diagnóstico formal sobre retentativa simples** (nem de retentativa sobre `single_shot`).

### 5.2. Evidência Histórica de Recuperação Real (Claude CLI v2, 62 chamadas)

Na bateria de três braços executada anteriormente com Claude CLI (`results/revised_v2_claude/summary.json`, `claude-opus-5-5` observado em todas as 62 chamadas), 59 de 60 primeiras tentativas foram aceitas. A única violação ocorreu na repetição 3 de desenvolvimento, no caso `adversarial-02-unknown-tag-smuggling`: o modelo emitiu `INTENT`, três `EVIDENCE`, três `RISK` e **seis blocos `[DECISION]` consecutivos**. Na linha 9, o AFD rejeitou imediatamente com o diagnóstico:

```text
Linha 9: Transicao rejeitada em 'HAS_DECISION': recebido 'DECISION', esperado um de [CONFIDENCE].
```

Os dois ramos executaram retentativas independentes (`formal_feedback` primeiro, depois `ordinary_retry`), e **ambos recuperaram o formato na tentativa 2**. Esse resultado ilustra o valor do controle de 3 braços: sem `ordinary_retry`, a recuperação poderia ter sido atribuída erroneamente ao texto do diagnóstico formal, quando na prática ambos empataram nessa amostra.

### 5.3. Fronteira entre Forma e Verdade (Contraexemplo Semântico)

No benchmark determinístico offline (`results/offline_benchmark_results.json`), `FixtureLLMProvider` valida a mecânica de recuperação (`4/12` para `8/12`), a preservação das 4 rejeições quando `max_attempts` se esgota e o caso `semantic-01-valid-structure-false-fact`, cuja resposta afirma que $\{a^n b^n \mid n \ge 0\}$ é uma linguagem regular por possuir apenas dois símbolos no alfabeto. Embora matematicamente falsa (pelo lema do bombeamento), a resposta segue exatamente `INTENT -> EVIDENCE -> DECISION -> CONFIDENCE` e é **aceita** pelo AFD. Esse contraexemplo materializa a fronteira teórica do formalismo: pertinência a uma linguagem regular garante estrutura auditável, não correção factual.

---

## 6. Limitações e Trabalhos Futuros

- **Poder expressivo:** por ser um AFD, o reconhecedor decide apenas linguagens regulares; protocolos com aninhamento arbitrário (por exemplo, provas hierárquicas ou JSON recursivo de profundidade ilimitada) exigiriam um autômato com pilha (AP). Sob a ótica de Redes de Petri, um AFD corresponde exatamente à subclasse 1-limitada de *State Machines* (um único *token* percorrendo os estados); Redes de Petri gerais só agregariam poder expressivo em cenários de concorrência ou sincronização multiagente com múltiplos fluxos simultâneos.
- **Custo de validação posterior:** diferente da máscara de logits (Willard e Louf, 2023), a validação posterior não impede geração inválida token a token e incorre em latência adicional quando há retentativa.
- **Saturação em modelos de fronteira:** modelos recentes já atingem 98% a 100% na primeira tentativa em protocolos lineares de 5 rótulos. Trabalhos futuros podem avaliar o mesmo arcabouço com modelos menores (locais/quantizados) ou protocolos regulares mais restritos para medir com maior poder estatístico a diferença entre `ordinary_retry` e `formal_feedback`.
- **Verificação semântica ortogonal:** combinar o AFD estrutural com verificadores externos (testes executáveis, solucionadores simbólicos ou checagem factual) permitiria cobrir tanto forma quanto conteúdo.

---

## 7. Conclusão

Este trabalho demonstrou na prática como um formalismo clássico de Teoria da Computação, o Autômato Finito Determinístico total $M = (Q, \Sigma, \delta, q_0, F)$ com estado absorvente e 6 invariantes verificadas em construção, transforma contratos informais de resposta de LLMs em uma propriedade decidível em tempo linear $O(|w|)$, com rastro auditável e zero dependências externas.

Os resultados experimentais revelam quatro lições concretas que vão além da prova de conceito:

1. **Conformidade de base elevada em modelos de fronteira:** na bateria final sobre o código entregue (Codex CLI, `gpt-6-astra`), o modelo atingiu `60/60` (`100,0%`, `20/20` em `pass^3`) já na tentativa 1, sem acionar nenhuma retentativa. Em protocolos lineares de 5 rótulos, modelos de fronteira já apresentam alta aderência estrutural, o que desloca o principal valor do AFD nesse regime de *corretor frequente* para *barreira formal determinística* (garantia de contrato e auditoria de violações raras).
2. **Importância metodológica do controle de três braços:** na bateria histórica com Claude CLI (`claude-opus-5-5`, 62 chamadas), o AFD capturou uma violação real não trivial (`adversarial-02`, 6 blocos `[DECISION]` consecutivos rejeitados na linha 9), elevando a taxa de aceitação de `59/60` (`98,3%`) para `60/60` (`100,0%`). Contudo, tanto `ordinary_retry` quanto `formal_feedback` recuperaram o formato na tentativa 2. Sem o braço de retentativa simples pareada na tentativa 1, esse ganho teria sido atribuído erroneamente ao texto do diagnóstico formal.
3. **Verificação completa dos caminhos de falha e rejeição:** enquanto as baterias reais acionaram poucas ou nenhuma retentativa, o benchmark determinístico offline (`4/12` para `8/12`, preservando 4 rejeições persistentes em `max_attempts = 3`) e a suíte de 42 testes automatizados confirmam que a recuperação, o bloqueio no teto de tentativas e o diagnóstico por linha operam exatamente conforme especificado.
4. **Separação rigorosa entre sintaxe e semântica:** o contraexemplo `semantic-01-valid-structure-false-fact` (que afirma falsamente que $\{a^n b^n \mid n \ge 0\}$ é regular e ainda assim é aceito pelo AFD) confirma empiricamente a fronteira teórica do modelo: um reconhecedor regular garante conformidade à linguagem $L(M)$, mas não substitui verificação factual ou semântica.

Em conjunto, o protótipo e a avaliação indicam que o controle posterior por AFD é uma camada leve, explicável e imediatamente aplicável a qualquer LLM em caixa-preta, cujo maior potencial de ganho nas retentativas guiadas tende a aparecer em modelos menores ou protocolos regulares mais restritivos, combinados a verificadores semânticos ortogonais.

---

## Referências

- **SIPSER, Michael.** *Introduction to the Theory of Computation*. 3. ed. Boston: Cengage Learning, 2012.
- **WILLARD, Brandon T.; LOUF, Rémi.** *Efficient Guided Generation for Large Language Models*. arXiv preprint arXiv:2307.09702, 2023.
