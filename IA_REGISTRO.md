# Registro de Uso de Inteligência Artificial Generativa

Este arquivo documenta integralmente os prompts relevantes, resumos das respostas, datas e formas de verificação do uso de ferramentas de IA generativa neste projeto, em complemento ao **Apêndice A** do relatório.

---

## Registro 1 — Template do relatório no Google Docs
- **Data:** 24–25/11/2026
- **Ferramenta / Modelo:** Gemini 4 Neon (Antigravity)
- **Etapa / Seção:** Relatório (estrutura inicial / Seção 10)
- **Prompt relevante (texto integral):**
  > "Preciso de ajuda para fazer um trabalho de Algebra Linear que estou fazendo em dupla, por enquanto me ajude com o template do relatorio, preciso que deixe meu documento do google igual ao template fornecido para seguir as regras do trabalho"
  > (Complementos: envio das matrículas `20222bsi0474` e `20222bsi0458`, escolha da estrutura obrigatória da Seção 10 e escolha do município de Vitória.)
- **Resumo da resposta:** Configuração do Google Docs em A4 com margens ABNT/Ifes (3 cm / 2 cm), estilos Times New Roman 12 pt, estrutura obrigatória (pré-textuais, Seções 1–6, Referências e Apêndices A–C) e tabelas no padrão IBGE.
- **Decisão e verificação:** Aceito e revisado pela dupla comparando com `TemplateRelatorio.tex` e o enunciado oficial.

---

## Registro 2 — Planejamento da estrutura do repositório e base inicial
- **Data:** 26–29/11/2026
- **Ferramenta / Modelo:** Gemini 4 Neon (Antigravity)
- **Etapa / Seção:** Organização do repositório / Etapa 1 (Aquisição)
- **Prompt relevante (texto integral):**
  > "me fale como ficara a estrutura do projeto, quero fazer manualmente cada arquivo"
  > "onde baixar os dados?"
  > "certo, faça download.py"
  > "preciso que faça Base do repo (Dia 1): .gitignore, requirements.txt, esboço do README.md e IA_REGISTRO.md. e me fale o que preciso instalar"
- **Resumo da resposta:** Definição da árvore de pastas exigida pela Seção 11, indicação das URLs oficiais (API InfoDengue, API IBGE localidades e Censo 2022 tabela 4714/var 93, Sesa-ES), código de `src/download.py` com manifesto SHA-256 e arquivos base (`.gitignore`, `requirements.txt`, `README.md`, `IA_REGISTRO.md`).
- **Decisão e verificação:** `Aceito com revisão manual; testado na execução única de python src/download.py e conferência de data/MANIFEST.txt.`

---

## Registro 3 — Núcleo matemático: blocos A e B de `src/markov.py`
- **Data:** 03/12/2026
- **Ferramenta / Modelo:** Claude Code — Claude Opus 5.5 (`claude-opus-5-5`)
- **Etapa / Seção:** Etapas 1–3 / `src/markov.py` (blocos A e B) e `tests/test_markov.py`
- **Prompt relevante (texto integral):**
  > "negocio é o seguinte, nos estamos na pasta do meu repositorio do meu trabalho de Algebra Linear, na minha pasta downloads, tem o pdf Trabalho A Dengue que é as especificacoes do trabalhos, e nas imagens em anexo tem o contexto do nosso trabalho, a principio eu quero comecar implementando os markov, pra gente comecar, quero que voce me diz do que se trata os markov e como vamos implmentar eles"
  > (Anexos: capturas da estrutura de repositório planejada no Registro 2.) Em seguida: "sim" (aceitando começar pelos blocos A e B com os testes da Tabela 1).
- **Resumo da resposta:** Explicação de cadeias de Markov aplicadas aos níveis de alerta e plano de `src/markov.py` em blocos (A: estimação; B: estacionária; C: espectro/potências; D: primeira passagem; E: absorvente; F: previsão e testes). Código gerado: calendário epidemiológico (SE 53 pela regra da semana que contém 4 de janeiro), `contar_transicoes` (sem atravessar lacunas, rejeita duplicatas), `estimar_P` (MLE e Laplace), `erro_padrao`, `eh_estocastica`, `frequencia_empirica`, `evoluir`, π por sistema linear, por método das potências explícito e por autovetor à esquerda, `menor_k_primitiva` e `limite_wielandt`; 26 testes pytest.
- **Decisão e verificação:** `Aceito após revisão pela dupla`. Verificado por `pytest` (26 testes passando: Tabela 1 — π, e1P⁴, ‖e1P²⁰−π‖₁, menor k = 2 — com erro < 10⁻⁶; concordância dos 3 métodos < 10⁻¹⁰; série manual com lacuna e SE 53). Regra do calendário conferida contra a coluna `data_iniSE` das 574 semanas de Serra.

---

## Registro 4 — Núcleo matemático: blocos C a F de `src/markov.py`
- **Data:** 03/12/2026
- **Ferramenta / Modelo:** Claude Code — Claude Opus 5.5 (`claude-opus-5-5`)
- **Etapa / Seção:** Etapas 4–8 / `src/markov.py` (blocos C, D, E e F) e `tests/test_markov.py`
- **Prompt relevante (texto integral):**
  > "faz o seguinte entao, pode seguir as fases nesse mesmo Pr e depois me mande aqui no chat um nome e desc para PR"
- **Resumo da resposta:** Código gerado: `segmentos` (trechos sem lacuna); bloco C — `espectro`, `modulo_lambda2`, `meia_vida`, `potencia_quadrados` (quadrados sucessivos explícitos), `diagonalizar` (com κ₁(V)), `potencia_diagonal`, `curvas_convergencia`; bloco D — `permanencia_media`, `pmf_geometrica`, `corridas_completas` (exclui corridas censuradas), M por 4 sistemas 3×3 e pela matriz fundamental Z, `primeira_passagem_empirica`; bloco E — `absorvente` (N, t, Var, B), `neumann`, `episodios` (amarelo vindo do verde até 1 ou 4), `ic_wilson`; bloco F — `pares_horizonte`, `prever`, `brier`, `log_score` (piso 10⁻⁶), G² explícito e por `scipy.stats.chi2_contingency`, cadeia de 2ª ordem em 16 estados (contagem, estimação com linha de 1ª ordem para pares não observados, verificação de estrutura, marginal), log-verossimilhança, parâmetros livres e BIC. 39 novos testes (65 no total).
- **Decisão e verificação:** `Aceito após revisão pela dupla`. Verificado por `pytest` (65 testes passando): Tabela 1 completa — espectro, meia-vida, m₁₄, m₄₁, mⱼⱼ, t, Var e B — com erro < 10⁻⁶; concordância entre métodos independentes (P⁵² por quadrados × diagonalização, M por sistemas × Z, N por inversa × Neumann, G² por duas implementações, Wilson × `scipy.stats.binomtest`); traço/determinante; Kac; B1 = 1; exemplos construídos à mão para corridas, primeira passagem empírica, episódios e contagem de 2ª ordem. Execução de teste sobre os dados reais de Serra e Vitória sem erros.

---

## Registro 5 — Acesso aos dados congelados e Etapa 1
- **Data:** 04/12/2026
- **Ferramenta / Modelo:** Claude Opus 5.5 e Gemini 4 Neon (Antigravity)
- **Etapa / Seção:** Etapa 1 / `src/dados.py`, `src/etapa1.py`, `tests/test_etapa1.py` e conferência assistida do Canal 2
- **Prompt relevante (texto integral):**
  > "sim" (aceitando montar `src/etapa1.py` integrado ao `src/markov.py`), seguido de solicitação de ajustes pontuais de legibilidade/verificação e apoio na leitura das 20 semanas sorteadas nas páginas do portal InfoDengue para `data/conferencia/canal2_manual.csv`.
- **Resumo da resposta:** Criação do módulo offline `src/dados.py`, implementação completa da Etapa 1 (`src/etapa1.py` com auditoria dos 78 municípios, checagem SHA-256, verificação independente de lacunas por `data_iniSE`, sorteio/conferência do Canal 2, resumo anual do Canal 3 e figuras em P&B/escala de cinza), testes unitários (`tests/test_etapa1.py`) e tabela de conferência visual do portal InfoDengue (SE 47/2026).
- **Decisão e verificação:** Aceito e revisado manualmente no VS Code; validado com `pytest -q` (72 testes passando) e `python -m src.etapa1` (9/9 verificações `True` em `results/tabelas/e1_verificacoes.csv`, incluindo 20/20 semanas no Canal 2 e 79/79 hashes SHA-256).

---

## Registro 6 — Revisão da Etapa 1 e correção do hash do CSV do IBGE
- **Data:** 04/12/2026
- **Ferramenta / Modelo:** Claude Code — Claude Opus 5.5 (`claude-opus-5-5`)
- **Etapa / Seção:** Etapa 1 / `.gitattributes`, `data/ibge_es_municipios.csv`, `results/tabelas/e1_canal2_conferencia.csv`
- **Prompt relevante (texto integral):**
  > "beleza, eu entrei na branch da etapa1 onde o paulo já fez, revisa antes da gente seguir"
  > "pode ser, aonde vai ficar essa pasta?" (aceitando clonar o repositório fora do iCloud)
  > "pode commitar"
- **Resumo da resposta:** Revisão de `src/dados.py`, `src/etapa1.py` e dos resultados da Etapa 1. Em um clone limpo, o SHA-256 de `data/ibge_es_municipios.csv` não conferia com o manifesto: o arquivo foi gravado com fins de linha CRLF (padrão do `csv.DictWriter`), o manifesto registrou esse hash e o git converteu o arquivo para LF no commit. Correção: `.gitattributes` com `data/** -text` e restauração dos bytes CRLF originais (sem alterar o conteúdo). Regeneração da conferência do Canal 2, que estava desatualizada em relação a `canal2_manual.csv`. Pendências apontadas: comparação do Canal 3 com o boletim da Sesa, Canal 2 como verificação obrigatória, prompts integrais no Registro 5.
- **Decisão e verificação:** Aceito após revisão pela dupla. Verificado em clone limpo: SHA-256 do arquivo restaurado (e do blob armazenado pelo git) igual ao do manifesto; `python -m src.etapa1` com 79/79 hashes e todas as verificações obrigatórias `True`.

---

## Registro 7 — Etapa 2: estimação de P̂, incerteza e suavização
- **Data:** 04/12/2026
- **Ferramenta / Modelo:** Claude Code — Claude Opus 5.5 (`claude-opus-5-5`)
- **Etapa / Seção:** Etapa 2 / `src/etapa2.py`, `tests/test_etapa2.py`
- **Prompt relevante (texto integral):**
  > "quero seguir para a etapa2, a gente depende da etapa1?"
  > "nao vamos aprovar esse pr do paulo agora, estamos deixando os pr para o final, eu preciso somente que voce revise a pr do paulo para ter entedimento e seguirmos com a etapa2"
- **Resumo da resposta:** `src/etapa2.py` calcula C, P̂ (máxima verossimilhança), erros-padrão e P̂ suavizada por Laplace (α = 0,5) para Serra, Vitória e ES agregado (soma das 78 matrizes de contagens), mede ‖π − π^(α)‖₁, tabela de assimetria (subir/permanecer/descer) e zeros de C, mapas de calor em escala de cinza e verificações obrigatórias. 4 testes em `tests/test_etapa2.py`.
- **Decisão e verificação:** Aceito após revisão pela dupla. Verificado por `pytest` e por `python -m src.etapa2`: P̂ ≥ 0 e P̂1 = 1 com tolerância 10⁻¹² (MLE e Laplace, nos 3 recortes); soma de C igual às transições válidas da Etapa 1 em Serra (573), Vitória (573), ES (44.694) e em cada um dos 78 municípios.

---

## Registro 8 — Etapa 3: distribuição estacionária, primitividade e frequência empírica
- **Data:** 05/12/2026 (revisão aplicada em 07/12/2026)
- **Ferramenta / Modelo:** Gemini 4 Neon (Antigravity)
- **Etapa / Seção:** Etapa 3 / `src/etapa3.py`, `tests/test_etapa3.py` e revisão dos artefatos gerados
- **Prompt relevante (texto integral):**
  > (Em continuidade à sessão em que o PDF oficial do enunciado e a estrutura da Etapa 3 — cálculo de π por 3 métodos independentes, primitividade vs. limite de Wielandt e frequência empírica — já estavam carregados no contexto.)
  > "certo, podemos ir para a etapa3"
  > "certo, acabei de rodar pytest -q python -m src.etapa3 analise os arquivos resultantes(figuras e tabelas) para ver se estao corretos"
  > "Revisao do ryan no pr da etapa 3: [captura de tela com os pontos de revisão sobre formatação dos CSVs, eixo Y dinâmico, verificação de iterações × |λ₂| e atualização do IA_REGISTRO.md]"
- **Resumo da resposta:** Implementação de `src/etapa3.py` (cálculo de π por sistema linear, método das potências explícito a partir de `e1`, `e4` e uniforme até `10⁻¹²` e autovetor à esquerda de `P̂ᵀ`; primitividade `menor_k` vs. limite de Wielandt; comparação com a frequência empírica; tabelas CSV com formatação numérica explícita para reprodutibilidade entre máquinas, figura P&B `e3_pi_vs_empirica.png` com eixo Y dinâmico e verificações obrigatórias incluindo coerência de iterações com `|λ₂|`) e de 4 testes unitários em `tests/test_etapa3.py`.
- **Decisão e verificação:** Aceito após revisão pela dupla (incluindo os ajustes apontados na revisão do PR pelo integrante 2); validado com `pytest -q` (95/95 testes passando, incluindo Tabela 1 em `test_etapa3.py`) e `python -m src.etapa3` (15/15 verificações `True` em `results/tabelas/e3_verificacoes.csv`, concordância entre os 3 métodos ≤ `1,99e-11`, resíduos ≤ `8,90e-13`, `k = 2 ≤ 10`, iterações coerentes com `|λ₂|` e valores de π idênticos aos de `e2_pi.csv`).

---

## Registro 9 — Etapa 4: espectro, meia-vida, P̂⁵² e convergência
- **Data:** 07/12/2026
- **Ferramenta / Modelo:** Claude Code — Claude Opus 5.5 (`claude-opus-5-5`)
- **Etapa / Seção:** Etapa 4 / `src/etapa4.py`, `tests/test_etapa4.py`
- **Prompt relevante (texto integral):**
  > "quero seguir para a etapa 4,o que precisamos?"
  > "pode começar a etapa 4, sobre o que voce disse, nos ja dividimos, eu vou fazer a 4 6 e 8, mas assim que fizermos a 4 fazemos o restante, pode seguir"
- **Resumo da resposta:** `src/etapa4.py` calcula, para Serra, Vitória e ES agregado, o espectro de P̂ (ordenado por módulo), |λ₂|, meia-vida, diagonalização com κ₁(V), P̂⁵² por quadrados sucessivos (laço explícito de `markov.potencia_quadrados`) e por VΛ⁵²V⁻¹ com a norma 1 da diferença, curvas ‖eᵢP̂ⁿ − π‖₁ (n até 80) com a reta de referência C|λ₂|ⁿ (C = menor envelope a partir de n = 10) e a taxa de convergência observada por mínimos quadrados; tabelas CSV, figura em escala log legível em P&B e verificações. 4 testes em `tests/test_etapa4.py`, incluindo um caso com autovalores complexos.
- **Decisão e verificação:** Aceito após revisão pela dupla. Verificado por `pytest` (84 testes passando; Tabela 1: espectro, meia-vida 4,976086 e ‖e₁P²⁰ − π‖₁) e por `python -m src.etapa4` (15/15 verificações `True`: soma dos autovalores = traço e produto = determinante com erro ≤ 1,3e-15; ‖P̂⁵²_quadrados − P̂⁵²_diagonal‖₁ ≤ 7,8e-14; P̂⁵² estocástica; taxa observada a menos de 0,005 de |λ₂|).

---

## Registro 10 — Etapa 6: cadeia absorvente, série de Neumann e episódios empíricos
- **Data:** 07/12/2026
- **Ferramenta / Modelo:** Claude Code — Claude Opus 5.5 (`claude-opus-5-5`)
- **Etapa / Seção:** Etapa 6 / `src/etapa6.py`, `tests/test_etapa6.py`
- **Prompt relevante (texto integral):**
  > "sim pode fazer os commits na minha autoria, e depois seguir na etapa6 mas me confirme aqui antes de iniciar a 6"
  > "pode começar"
- **Resumo da resposta:** `src/etapa6.py` calcula, para Serra, Vitória e ES agregado: (a) nível 4 absorvente — N, t, Var e desvio-padrão; (b) transientes {2, 3} e absorventes {1, 4} — B = NR; (c) episódios empíricos (entrada em 2 vindo de 1 até a primeira visita a 1 ou 4; no ES, somados nos 78 municípios) com proporção terminada em 4 e IC de Wilson de 95%; (d) erro ‖∑ₖ₌₀ᴷ Qᵏ − N‖₁ por K (soma incremental) até 10⁻¹⁰, conferido com `markov.neumann`, raio espectral de Q e menor m com ‖Qᵐ‖∞ < 1 (Proposição 4). Tabelas CSV, figuras P&B (`e6_neumann.png`, `e6_B_vs_empirico.png`) e verificações. 4 testes em `tests/test_etapa6.py`.
- **Decisão e verificação:** Aceito após revisão pela dupla. Verificado por `pytest` (88 testes passando; Tabela 1: t, Var e B) e por `python -m src.etapa6` (24/24 verificações `True`: B1 = 1 com erro ≤ 2,2e-16; t = mᵢ₄ da primeira passagem com erro ≤ 2,8e-14; N pela inversa = Neumann com erro < 10⁻¹⁰; I − Q invertível; B dentro do IC de 95% nos três recortes).

---

## Registro 11 — Etapa 5: permanência, corridas, primeira passagem e fórmula de Kac
- **Data:** 07/12/2026
- **Ferramenta / Modelo:** Gemini 4 Neon (Antigravity)
- **Etapa / Seção:** Etapa 5 / `src/etapa5.py`, `tests/test_etapa5.py` e revisão dos artefatos gerados
- **Prompt relevante (texto integral):**
  > Implemente a Etapa 5 do Trabalho Prático (Tema A – Álgebra Linear) criando `src/etapa5.py` e `tests/test_etapa5.py`, seguindo o mesmo estilo enxuto, claro (nível graduação) e 100% offline de `src/etapa2.py` e `src/etapa3.py`, reutilizando as funções do Bloco D já existentes em `src/markov.py` e `src/dados.py`.
  >
  > Requisitos obrigatórios da Etapa 5 (para Serra, Vitória e ES agregado):
  > 1. Permanência média teórica `1 / (1 - p_ii)` (`mk.permanencia_media`) comparada às durações observadas das corridas completas (`mk.corridas_completas`, excluindo corridas censuradas pelo início, fim ou lacunas), registrando quantidade de corridas, média, mediana e desvio-padrão em cada nível. No ES agregado, extrair as corridas município a município e concatenar os arrays (nunca concatenar séries de municípios diferentes antes de extrair corridas).
  > 2. Para o nível 4, comparar o histograma empírico das durações das corridas com a distribuição geométrica implicada pelo modelo (`mk.pmf_geometrica`), salvando tabela com as frequências observadas × teóricas e a figura `results/figuras/e5_duracoes_nivel4.png` (300 DPI, 100% legível em impressão preto e branco com barras/linhas/marcadores distintos).
  > 3. Montar a matriz de tempos médios de primeira passagem `M = (m_ij)` pelos dois caminhos independentes:
  >    - quatro sistemas lineares 3×3 (`mk.primeira_passagem_sistemas`);
  >    - matriz fundamental `Z = (I - P + 1π)^(-1)` (`mk.primeira_passagem_Z`).
  >    Salvar as matrizes `M` com no máximo 6 casas decimais e registrar a discrepância máxima entre os dois métodos.
  > 4. Conferir a fórmula de Kac (`m_jj == 1 / pi_j`) com tolerância 10^-10 nos três recortes.
  > 5. Calcular nos dados os tempos empíricos de primeira passagem de 1 para 4 e de 4 para 1 (`mk.primeira_passagem_empirica`, também calculando município a município no ES agregado) e compará-los com `m_14` e `m_41` (com número de observações, média, mediana e desvio-padrão).
  > 6. Gerar `results/tabelas/e5_verificacoes.csv` verificando: fórmula de Kac até 10^-10, concordância entre `M` por sistemas lineares e por matriz fundamental `Z` até 10^-10, e positividade das permanências/tempos médios.
  >
  > Testes (`tests/test_etapa5.py`):
  > - Reproduzir `m_14`, `m_41` e `m_jj = 1/pi_j` da Tabela 1 (`P_ref`) com erro absoluto < 10^-6.
  > - Testar concordância entre `primeira_passagem_sistemas` e `primeira_passagem_Z`, fórmula de Kac até 10^-10, permanência média e corridas/tempos empíricos em série sintética pequena construída à mão, além de `montar_verificacoes`.
  >
  > Mantenha marcação `# [IA] ... # [/IA]` nos dois arquivos, evite artifícios desnecessários de Python e rode `pytest -q` e `python -m src.etapa5` ao final para conferir os resultados gerados.
- **Resumo da resposta:** Implementação de `src/etapa5.py` (permanência teórica × corridas completas extraídas município a município, histograma × distribuição geométrica no nível 4 em `e5_duracoes_nivel4.png`, matriz `M` por sistemas 3×3 e por matriz fundamental `Z`, verificação da fórmula de Kac e tempos empíricos `1→4` e `4→1` com contagem `n_censuradas`) e de 3 testes unitários em `tests/test_etapa5.py`, seguidos de revisão dos 9 artefatos gerados em `results/` e ajustes após revisão do PR #8.
- **Decisão e verificação:** Aceito após revisão da dupla (PR #8); validado com `pytest -q` (91/91 testes passando, incluindo `m_14`, `m_41`, `m_jj` da Tabela 1 e contagem de censuradas em `test_etapa5.py`) e `python -m src.etapa5` (9/9 verificações `True` em `results/tabelas/e5_verificacoes.csv`, erro de Kac ≤ `2,84e-14` e discrepância sistemas 3×3 × `Z` ≤ `1,71e-13`).

---

## Registro 12 — Etapa 7: previsão fora da amostra (2015–2022 × 2023–2025)
- **Data:** 07/12/2026
- **Ferramenta / Modelo:** Gemini 4 Neon (Antigravity)
- **Etapa / Seção:** Etapa 7 / `src/etapa7.py`, `tests/test_etapa7.py` e artefatos em `results/`
- **Prompt relevante (texto integral):**
  > "Implemente a Etapa 7 do Trabalho Prático (Tema A – Álgebra Linear) criando `src/etapa7.py` e `tests/test_etapa7.py`, seguindo o mesmo estilo enxuto e 100% offline de `src/etapa2.py` e `src/etapa3.py`, reutilizando as funções do Bloco F já existentes em `src/markov.py` e `src/dados.py`. Requisitos obrigatórios da Etapa 7 (para Serra e Vitória): 1. Separação temporal rigorosa sem vazamento de dados: Treino (2015–2022): estimar `P_treino` (`mk.estimar_P`) e `pi_treino` (`mk.pi_sistema_linear`) usando exclusivamente semanas e transições de 2015 a 2022 (nenhuma observação de 2023–2025 pode entrar na estimação). Teste (2023–2025): para cada semana `t` de teste e horizonte `h ∈ {1, 4, 8}`, obter os pares `(X_t, X_{t+h})` dentro de 2023–2025 (`mk.pares_horizonte`) e gerar a previsão `p_t = e_{X_t} @ P_treino^h` (`mk.prever`). 2. Comparar a cadeia de Markov com as duas referências obrigatórias nos mesmos pares de teste: Persistência (`p_t = e_{X_t}`); Climatologia (`p_t = pi_treino`). 3. Avaliar cada combinação município × horizonte × método pela pontuação de Brier multicategoria (`mk.brier`) e pela pontuação logarítmica com piso `10^-6` (`mk.log_score`). 4. Salvar em `results/tabelas/`: `e7_previsao.csv`, `e7_P_treino_serra.csv`, `e7_P_treino_vitoria.csv`, `e7_pi_treino.csv`, `e7_serie_2024_h4.csv` e `e7_verificacoes.csv`. 5. Gerar a figura `results/figuras/e7_previsao_2024_h4.png` (300 DPI, 100% legível em impressão preto e branco com tipos de linha/marcadores distintos): gráfico de 2024 (para Serra e Vitória) mostrando, alinhado pela semana-alvo `t+4`, a probabilidade prevista de nível 4 em `h = 4` e o nível observado. Testes (`tests/test_etapa7.py`): Verificar que o recorte treino/teste não vaza nenhuma semana de 2023–2025 para `P_treino` ou `pi_treino`; verificar que todas as previsões somam 1 e são não negativas; validar Brier e log-score (incluindo o piso `10^-6`) em uma série sintética pequena conferida à mão, e testar `montar_verificacoes`."
- **Resumo da resposta:** Implementação de `src/etapa7.py` (separação temporal 2015–2022 × 2023–2025, estimação de `P̂_treino` e `π_treino`, avaliação de Markov × persistência × climatologia em `h ∈ {1, 4, 8}` por Brier e log-score com piso `10⁻⁶`, série semanal e figura P&B de 2024 em `h = 4` e tabela de verificações) e de 4 testes unitários em `tests/test_etapa7.py`, além da inspeção das tabelas e da figura `e7_previsao_2024_h4.png`.
- **Decisão e verificação:** Aceito após revisão pela dupla; validado com `pytest -q` (95/95 testes passando, incluindo ausência de vazamento e conferência manual de Brier/log-score com piso `10⁻⁶`) e `python -m src.etapa7` (8/8 verificações `True` em `results/tabelas/e7_verificacoes.csv`: `P̂_treino` estocástica, treino `201501..202252` disjunto do teste `202301..202553`, e todas as previsões somando 1 com desvio máximo `3,3e-16`).

---

## Registro 13 — Etapa 5: diagnóstico de onde a cadeia de 1ª ordem se ajusta mal
- **Data:** 08/12/2026
- **Ferramenta / Modelo:** Claude Opus 5.5 (Claude Code)
- **Etapa / Seção:** Etapa 5 / `src/etapa5.py` (bloco "5. Diagnóstico do ajuste", coluna `dp_geometrico`), `tests/test_etapa5.py` e novos artefatos em `results/`
- **Prompt relevante (texto integral):**
  > "voltando na etapa 5, o paulo pediu pra eu arrumar onde o modelo fica mal ajustado"
  >
  > (pergunta da IA: investigar no código, só texto do relatório ou os dois?) "qual voce recomendaria para o trabalho seguindo as especificacao do professor?"
  >
  > (pergunta da IA: em qual branch?) "Na branch etapa5"
- **Resumo da resposta:** A IA recomendou não alterar o modelo (o enunciado pede "conservar resultados inesperados e investigá-los" e não alterar dados para obter conclusão) e sim medir o desajuste. Implementou: fração de corridas de 1 semana × `1 - p_ii` com IC de Wilson (`e5_duracao_1.csv`); DP da geométrica ao lado do DP observado (`e5_permanencia.csv`); curva de sobrevivência do nível 4 em escala log (`e5_sobrevivencia_nivel4.png`); decomposição `m_ij = 1/(1 - p_ii) + Σ_{k≠i,j} p_ik/(1 - p_ii) m_kj`, teórica e empírica (`e5_decomposicao_passagem.csv`); bootstrap paramétrico com `default_rng(2026)` e 1000 réplicas para Serra e Vitória (`e5_bootstrap_passagem.csv`); 5 testes novos.
- **Decisão e verificação:** Aceito após revisão pela dupla (PR #8). Validado com `pytest -q` (96/96) e `python -m src.etapa5` (21/21 verificações `True`, incluindo as decomposições teórica e empírica somando `m_ij` e a média empírica). Resultados principais: no ES, `Pr(D = 1)` observada fica fora do IC de Wilson nos 4 níveis (nível 3: 0,026 × 0,413; nível 4: 0,041 × 0,107); em Serra e Vitória todos os ICs contêm a geométrica, e as médias empíricas de `m_14` e `m_41` caem dentro da faixa de 95% do bootstrap (Vitória `m_41`: 11,03 em [5,94; 38,57]).

---

## Registro 14 — Etapa 8: sazonalidade, ordem da cadeia e comparação entre municípios
- **Data:** 08/12/2026
- **Ferramenta / Modelo:** Claude Code — Claude Opus 5.5 (`claude-opus-5-5`)
- **Etapa / Seção:** Etapa 8 / `src/etapa8.py`, `tests/test_etapa8.py`
- **Prompt relevante (texto integral):**
  > Implemente a Etapa 8 do Trabalho Prático (Tema A – Álgebra Linear) criando `src/etapa8.py` e `tests/test_etapa8.py`, seguindo o mesmo estilo enxuto, claro (nível graduação) e 100% offline de `src/etapa2.py`, `src/etapa3.py` e `src/etapa5.py`. Reutilize as funções do Bloco F já existentes em `src/markov.py` (`estatistica_G2`, `estatistica_G2_contingencia`, `contar_transicoes_2a_ordem`, `estimar_P_2a_ordem`, `respeita_estrutura_2a_ordem`, `colapsar_2a_ordem`, `marginal_2a_ordem`, `log_verossimilhanca`, `parametros_livres`, `bic`) e as de `src/dados.py` e `src/etapa2.py`. Não altere `src/markov.py`; se precisar de uma função auxiliar nova, coloque em `src/etapa8.py`.
  >
  > Pergunta da etapa: "A dinâmica é a mesma em toda parte e em todo tempo?"
  >
  > Requisitos obrigatórios:
  >
  > (a) Sazonalidade (ES agregado)
  > 1. Separar as transições válidas pela semana de ORIGEM: A = transições que começam nas SE 1–26; B = SE 27 em diante (a SE 53 entra em B). Fazer a separação município a município (nenhuma transição atravessa lacuna nem a fronteira entre municípios) e somar as 78 matrizes para obter C_A e C_B do ES.
  > 2. Estimar P̂_A e P̂_B (`mk.estimar_P`) e testar a homogeneidade com G² (`mk.estatistica_G2`), com gl = Σ_i (c_i − 1), em que c_i é o número de entradas positivas da linha i da matriz agregada C_A + C_B. Comparar com o quantil 0,95 da qui-quadrado e registrar G², gl, quantil e p-valor. Conferir G² por uma segunda implementação (`mk.estatistica_G2_contingencia`). Salvar também uma tabela com c_i por linha, para justificar os graus de liberdade no relatório.
  > 3. Calcular a matriz anual A = P̂_A^26 · P̂_B^26 por dois caminhos (`mk.potencia_quadrados` e `np.linalg.matrix_power`) e registrar a discrepância. Calcular a distribuição estacionária de A por dois métodos (`mk.pi_sistema_linear` e `mk.pi_autovetor`) e compará-la com o π do ES agregado (da matriz de todas as transições), por ‖π_A − π‖₁ e nível a nível.
  >
  > (b) Ordem (Serra)
  > 4. Montar C2 (16 × 16) com `mk.contar_transicoes_2a_ordem` e P̂2 com `mk.estimar_P_2a_ordem`. Listar numa tabela os pares (i, j) nunca observados, cujas linhas recebem a linha j da 1ª ordem.
  > 5. Para comparar as ordens 1 e 2 sobre a MESMA amostra de triplas, usar C1 = `mk.colapsar_2a_ordem(C2)` e P̂1 = `mk.estimar_P(C1)`. Calcular ℓ1, ℓ2 (`mk.log_verossimilhanca`), k1, k2 (`mk.parametros_livres`), n = número de triplas e o BIC de cada ordem. Registrar também, como sensibilidade, o BIC com a contagem conservadora de parâmetros (m(m−1) = 12 e m²(m−1) = 48).
  > 6. Calcular a distribuição estacionária da cadeia de 16 estados por dois métodos, sua marginal em X_t (`mk.marginal_2a_ordem`) e a distância ‖marginal − π^(1)‖₁ para o π da 1ª ordem de Serra.
  >
  > (c) Municípios
  > 7. Para todos os municípios elegíveis (coluna `elegivel` de `results/e1_auditoria.csv`, critério ≥ 5 semanas em cada nível e ≥ 400 transições): estimar P̂ e calcular π4 (sistema linear, conferido pelo autovetor), |λ2| (`mk.modulo_lambda2`) e m14 (`mk.primeira_passagem_sistemas`, conferido por `mk.primeira_passagem_Z`). Salvar uma tabela com todos os elegíveis (geocode, nome, população 2022, número de transições, π4, |λ2|, m14) e outra com os 10 maiores π4 e seus números de transições.
  > 8. Figura `results/figuras/e8_pi4_populacao.png`: π4 contra a população do Censo 2022 (`populacao_2022` em `data/ibge_es_municipios.csv`), eixo x em escala log, destacando Serra e Vitória com marcadores distintos e rótulos. 300 DPI, legível em impressão preto e branco (sem depender de cor).
  >
  > Arquivos gerados (todos os CSV com `float_format`, no máximo 6 casas decimais nas matrizes e notação científica `%.6e` para discrepâncias, para que regenerar em outra máquina não mude o último dígito):
  > - results/tabelas/e8_C_A_es.csv, e8_C_B_es.csv, e8_P_A_es.csv, e8_P_B_es.csv, e8_A_anual_es.csv
  > - results/tabelas/e8_G2.csv (G², G² da 2ª implementação, diferença, gl, quantil 0,95, p-valor, conclusão)
  > - results/tabelas/e8_gl_linhas.csv (c_i por linha)
  > - results/tabelas/e8_pi_anual.csv (π_A por 2 métodos × π do ES)
  > - results/tabelas/e8_ordem_bic.csv (ℓ, k, n, BIC para ordens 1 e 2, nas duas contagens de k)
  > - results/tabelas/e8_pares_nao_observados.csv
  > - results/tabelas/e8_pi16_serra.csv (π de 16 estados e marginal × π de 1ª ordem)
  > - results/tabelas/e8_municipios.csv e e8_top10_pi4.csv
  > - results/tabelas/e8_verificacoes.csv
  > - results/figuras/e8_pi4_populacao.png
  >
  > Verificações (em e8_verificacoes.csv; o script deve lançar `RuntimeError` se alguma falhar, como em `etapa5.py`):
  > - C_A + C_B igual à matriz de contagens do ES da Etapa 2 (igualdade exata de inteiros);
  > - G² pelas duas implementações concorda até 1e-8;
  > - P̂_A, P̂_B e A estocásticas (tol. 1e-12); A pelos dois caminhos concorda até 1e-12;
  > - π_A pelos dois métodos concorda até 1e-10;
  > - cada linha de P̂2 é estocástica (tol. 1e-12) e respeita a estrutura (i, j) → (j, k) (`mk.respeita_estrutura_2a_ordem`);
  > - soma de C1 colapsada = soma de C2 = n;
  > - π de 16 estados pelos dois métodos concorda até 1e-10;
  > - para cada município elegível: π pelos dois métodos até 1e-10 e m14 por sistemas × Z até 1e-10 (pode ser uma única linha com o máximo das discrepâncias).
  >
  > Testes (`tests/test_etapa8.py`), com séries sintéticas pequenas construídas à mão:
  > - separação A/B pela semana de origem, incluindo uma transição que começa na SE 26 (vai para A), uma na SE 27 (vai para B) e uma na SE 53 (vai para B), e uma lacuna que não pode gerar transição;
  > - G² calculado à mão num exemplo 2 × 2 simples e concordância entre as duas implementações;
  > - A = P_A^26 P_B^26 estocástica e igual pelos dois caminhos;
  > - P̂2 estocástica, respeitando a estrutura, e marginal somando 1;
  > - tabelas com colunas e tamanhos esperados e `montar_verificacoes` passando.
  >
  > Regras de código:
  > - Não forçar diferenças pequenas a zero (nada de `if abs(diff) < 1e-12: diff = 0.0`); registre o valor real.
  > - Não imprimir nem afirmar no código conclusões que não sejam verificadas; o script deve só imprimir os números (G² × quantil, BIC1 × BIC2, ‖π_A − π‖₁, ‖marginal − π‖₁ e o top 10).
  > - Qualquer aleatoriedade, se houver, usa `numpy.random.default_rng(2026)`.
  > - Mantenha a marcação `# [IA] <ferramenta> – <data> – <descrição>` e `# [/IA]` nos dois arquivos, evite artifícios desnecessários de Python e rode `pytest -q` e `python -m src.etapa8` ao final para conferir os resultados gerados.
- **Resumo da resposta:** `src/etapa8.py` com função própria `separar_por_semestre` (mesma regra de transição válida de `mk.contar_transicoes`, classificando pela SE de origem; SE 53 em B), somada município a município; P̂_A, P̂_B, G² por duas implementações e tabela de c_i; A = P̂_A²⁶P̂_B²⁶ por quadrados sucessivos e `matrix_power`; π de A por sistema linear e autovetor × π do ES. Para Serra: C2, P̂2 (pares sem triplas usam a linha j de P̂1 da mesma amostra), ℓ, k, BIC nas contagens efetiva e conservadora, π de 16 estados por dois métodos e marginal × π de 1ª ordem (todas as transições). Para os 26 elegíveis: π₄, |λ₂|, m₁₄ (com conferências), top 10 e figura P&B em escala log. Verificações com `RuntimeError` e 7 testes (séries à mão e simuladas com `default_rng(2026)`).
- **Decisão e verificação:** Aceito após revisão pela dupla (PR #9). Verificado por `pytest -q` (102 testes passando) e `python -m src.etapa8` (13/13 verificações `True`: C_A + C_B = C do ES da Etapa 2 exatamente; |G² − G²_contingência| = 3,5e-12; A pelos dois caminhos com diferença 0; π de A e π de 16 estados pelos dois métodos ≤ 1e-15; m₁₄ sistemas × Z ≤ 1e-13 nos 26 municípios).

---

## Registro 15 — Redação das Seções 4.1, 4.3, 4.5 e 4.7 e inserção de tabelas/figuras no relatório (Google Docs)
- **Data:** 07/12/2026
- **Ferramenta / Modelo:** Gemini (Antigravity)
- **Etapa / Seção:** Relatório no Google Docs / Tabela 1 (Seção 3.1), Seções 4.1, 4.3, 4.5 e 4.7, Lista de Figuras e Lista de Tabelas
- **Prompt relevante (texto integral):**
  > "Certo, preciso que agora você faça o relatorio(colocar os resultados(figuras e tabelas) siga o pdf do professor sobre o trabalho, porém só faça analise das etapas que eu fiquei responsavel(1,3,5 e 7) o resto das etapas o ryan irá fazer"
- **Resumo da resposta:** Preenchimento no Google Docs da Tabela 1 (conferência do Canal 2 — 20 semanas sorteadas), redação das Seções 4.1 (Etapa 1), 4.3 (Etapa 3), 4.5 (Etapa 5, incluindo os pontos da revisão do PR #8) e 4.7 (Etapa 7) com os cinco elementos obrigatórios (objetivo, procedimento, resultado, verificação e interpretação), inserção das Tabelas 2, 4, 6, 7, 8 e 10 lidas diretamente dos CSVs em `results/` e das Figuras 1, 2, 4, 6 e 9 em 300 DPI, além da atualização da numeração na Lista de Figuras e Lista de Tabelas preservando intactas as seções das Etapas 2, 4, 6 e 8.
- **Decisão e verificação:** Aceito com revisão pela dupla no Google Docs; todos os valores numéricos foram gerados diretamente a partir dos CSVs de `results/` e conferidos contra as saídas de `src/etapa1.py`, `src/etapa3.py`, `src/etapa5.py` e `src/etapa7.py`, com verificação do sumário e das imagens embutidas.

---

## Registro 16 — Script orquestrador `run_all.py` e documentação `README.md`
- **Data:** 08/12/2026
- **Ferramenta / Modelo:** Gemini (Antigravity)
- **Etapa / Seção:** Finalização do repositório / `run_all.py` e `README.md` (Seção 11)
- **Prompt relevante (texto integral):**
  > "certo , faça run_all.py e o readme.md para mim"
- **Resumo da resposta:** Criação do script offline `run_all.py` (executando `etapa1.main()` a `etapa8.main()` em sequência com medição de tempo por etapa e tempo total) e preenchimento completo do `README.md` conforme a Seção 11 do enunciado (nomes e matrículas, justificativa e elegibilidade de Vitória, versão do Python, comandos exatos de instalação/testes/execução, tempo real de execução, árvore de pastas e tabela de rastreabilidade de todas as figuras e tabelas do relatório).
- **Decisão e verificação:** Aceito após revisão manual; validado pela execução completa offline de `python run_all.py` (todas as 8 etapas concluídas com todas as verificações `[OK]` em ~23,2 s) e `pytest -q` (106/106 testes passando).

---

## Modelo para novos registros (copiar ao usar IA novamente)
- **Data:** DD/MM/2026
- **Ferramenta / Modelo:** [Nome e versão]
- **Etapa / Seção:** [Ex.: Etapa X / src/arquivo.py / Seção Y, pág. Z]
- **Prompt relevante:**
  > "[Colar prompt integral ou link compartilhado]"
- **Resumo da resposta:** [Resumo objetivo]
- **Decisão e verificação:** [Aceito / modificado / rejeitado + como foi verificado (pytest, cálculo manual, fonte original)]