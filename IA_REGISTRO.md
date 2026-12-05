# Registro de Uso de Inteligência Artificial Generativa

Este arquivo documenta integralmente os prompts relevantes, resumos das respostas, datas e formas de verificação do uso de ferramentas de IA generativa neste projeto, em complemento ao **Apêndice A** do relatório.

---

## Registro 1 — Template do relatório no Google Docs
- **Data:** 24–25/11/2026
- **Ferramenta / Modelo:** Gemini (Antigravity)
- **Etapa / Seção:** Relatório (estrutura inicial / Seção 10)
- **Prompt relevante (texto integral):**
  > "Preciso de ajuda para fazer um trabalho de Algebra Linear que estou fazendo em dupla, por enquanto me ajude com o template do relatorio, preciso que deixe meu documento do google igual ao template fornecido para seguir as regras do trabalho"
  > (Complementos: envio das matrículas `20222bsi0474` e `20222bsi0458`, escolha da estrutura obrigatória da Seção 10 e escolha do município de Vitória.)
- **Resumo da resposta:** Configuração do Google Docs em A4 com margens ABNT/Ifes (3 cm / 2 cm), estilos Times New Roman 12 pt, estrutura obrigatória (pré-textuais, Seções 1–6, Referências e Apêndices A–C) e tabelas no padrão IBGE.
- **Decisão e verificação:** Aceito e revisado pela dupla comparando com `TemplateRelatorio.tex` e o enunciado oficial.

---

## Registro 2 — Planejamento da estrutura do repositório e base inicial
- **Data:** 26–29/11/2026
- **Ferramenta / Modelo:** Gemini (Antigravity)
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
- **Ferramenta / Modelo:** Claude Opus 5.5 e Gemini (Antigravity)
- **Etapa / Seção:** Etapa 1 / `src/dados.py`, `src/etapa1.py`, `tests/test_etapa1.py` e conferência assistida do Canal 2
- **Prompt relevante (texto integral):**
  > "sim" (aceitando montar `src/etapa1.py` integrado ao `src/markov.py`), seguido de solicitação de ajustes pontuais de legibilidade/verificação e apoio na leitura das 20 semanas sorteadas nas páginas do portal InfoDengue para `data/conferencia/canal2_manual.csv`.
- **Resumo da resposta:** Criação do módulo offline `src/dados.py`, implementação completa da Etapa 1 (`src/etapa1.py` com auditoria dos 78 municípios, checagem SHA-256, verificação independente de lacunas por `data_iniSE`, sorteio/conferência do Canal 2, resumo anual do Canal 3 e figuras em P&B/escala de cinza), testes unitários (`tests/test_etapa1.py`) e tabela de conferência visual do portal InfoDengue (SE 47/2026).
- **Decisão e verificação:** Aceito e revisado manualmente no VS Code; validado com `pytest -q` (72 testes passando) e `python -m src.etapa1` (9/9 verificações `True` em `results/tabelas/e1_verificacoes.csv`, incluindo 20/20 semanas no Canal 2 e 79/79 hashes SHA-256).

---

## Modelo para novos registros (copiar ao usar IA novamente)
- **Data:** DD/MM/2026
- **Ferramenta / Modelo:** [Nome e versão]
- **Etapa / Seção:** [Ex.: Etapa X / src/arquivo.py / Seção Y, pág. Z]
- **Prompt relevante:**
  > "[Colar prompt integral ou link compartilhado]"
- **Resumo da resposta:** [Resumo objetivo]
- **Decisão e verificação:** [Aceito / modificado / rejeitado + como foi verificado (pytest, cálculo manual, fonte original)]