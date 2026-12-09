# Vigilância em Estados — Cadeias de Markov e a dinâmica dos alertas de dengue no Espírito Santo

Trabalho Prático (**Tema A**) da disciplina de **Álgebra Linear** — Bacharelado em Sistemas de Informação, **Instituto Federal do Espírito Santo (Ifes) – Campus Serra**, semestre letivo **2026/2**.

- **Professor:** Fidelis Zanetti de Castro
- **Integrantes:**
  - **Paulo Vitor Callegari Dalvi** — Matrícula `20222bsi0474`
  - **Ryan Lima Peçanha** — Matrícula `20222bsi0458`

## Objetivo

Modelar a dinâmica semanal dos níveis de alerta de dengue do sistema **InfoDengue** (`1 – verde`, `2 – amarelo`, `3 – laranja`, `4 – vermelho`) entre **2015 e 2025** como uma cadeia de Markov finita nos 78 municípios do Espírito Santo, respondendo à pergunta norteadora do trabalho:

> *Quanto da dinâmica semanal dos alertas de dengue pode ser descrito por uma matriz de transição, e o que essa matriz permite – e não permite – afirmar para orientar decisões de saúde pública no Espírito Santo?*

As análises comparam três recortes obrigatórios: **Serra** (município comum), **Vitória** (município escolhido) e o **agregado estadual do Espírito Santo** (soma das matrizes de contagens dos 78 municípios).

## Município escolhido e justificativa

- **Município escolhido:** **Vitória** (código IBGE `3205309`, 322.869 habitantes no Censo 2022).
- **Justificativa:** capital estadual e município contíguo a **Serra** (`3205002`, 520.653 habitantes) na Região Metropolitana da Grande Vitória, permitindo confrontar dois polos urbanos vizinhos com circulação intensa e histórico epidêmico recorrente.
- **Elegibilidade:** Vitória atendeu integralmente aos critérios do enunciado na primeira escolha (sem tentativas descartadas): **574 semanas observadas** (0 lacunas, 0 duplicatas), **573 transições válidas** (≥ 400) e ocupação de `[294, 139, 48, 93]` semanas nos níveis 1 a 4 (todos ≥ 5).

## Ambiente e comandos de execução

- **Versão do Python:** Python **3.12.0** (compatível com Python ≥ 3.10).
- **Dependências fixadas:** listadas em `requirements.txt` (`numpy==2.1.3`, `scipy==1.14.1`, `pandas==2.2.3`, `matplotlib==3.9.2`, `requests==2.32.3`, `pytest==8.3.3`).
- **Dados congelados:** baixados em execução única da API pública do InfoDengue e da API do IBGE em `29/11/2026` via `src/download.py`, preservados sem edição manual em `data/raw/` e `data/ibge_es_municipios.csv` com manifesto SHA-256 em `data/MANIFEST.txt`. Toda a execução de análise e testes é **100% offline** e determinística (`numpy.random.default_rng(2026)`).

### Instalação, testes e reprodução completa

```bash
# 1. Instalar dependências (recomendado em ambiente virtual .venv)
pip install -r requirements.txt

# 2. Executar toda a suíte de testes automatizados (Tabela 1 / P_ref e propriedades das Etapas 1–8)
pytest

# 3. Regenerar todas as tabelas (CSV) e figuras (PNG) em results/ de forma 100% offline
python run_all.py
```

### Tempo aproximado de execução

- **`pytest`:** ~**3 segundos** (`106` testes automatizados passando).
- **`python run_all.py`:** ~**23 segundos** em computador comum (muito abaixo do limite de 30 minutos):
  - Etapas 1 a 4 e 6 a 8: ~`0,5` a `2,6 s` cada;
  - Etapa 5: ~`14 s` (inclui bootstrap paramétrico com 1.000 réplicas).

Também é possível rodar qualquer etapa isoladamente (após a Etapa 1 gerar `results/e1_auditoria.csv`):

```bash
python -m src.etapa1   # ... até python -m src.etapa8
```

## Estrutura do repositório

```text
.
├── README.md                    # Documentação geral, execução e mapa de artefatos
├── IA_REGISTRO.md               # Registro integral de uso de IA generativa (Seção 10)
├── requirements.txt             # Versões fixadas das bibliotecas Python
├── run_all.py                   # Executa Etapas 1 a 8 em sequência (100% offline)
├── data/
│   ├── MANIFEST.txt             # Data/hora, URLs, contagem de linhas e SHA-256 (79 arquivos)
│   ├── ibge_es_municipios.csv   # Códigos IBGE e população do Censo 2022 dos 78 municípios
│   ├── conferencia/
│   │   └── canal2_manual.csv    # Conferência visual no portal InfoDengue (20 semanas)
│   └── raw/                     # 78 CSVs brutos congelados da API do InfoDengue
├── src/
│   ├── download.py              # Download único e geração do data/MANIFEST.txt
│   ├── dados.py                 # Leitura offline dos dados congelados e validação SHA-256
│   ├── markov.py                # Núcleo matemático (Blocos A a F)
│   └── etapa1.py ... etapa8.py  # Scripts independentes das 8 etapas
├── tests/
│   ├── test_markov.py           # Validação da Tabela 1 (P_ref) e propriedades gerais
│   └── test_etapa1.py ... test_etapa8.py
├── results/
│   ├── e1_auditoria.csv         # Auditoria consolidada dos 78 municípios (Etapa 1)
│   ├── tabelas/                 # Todas as tabelas CSV e verificações obrigatórias (e1..e8)
│   └── figuras/                 # Todas as figuras PNG em 300 DPI legíveis em P&B
└── relatorio/                   # PDF final do relatório (AL-2026-2-TemaA-20222bsi0474-20222bsi0458.pdf)
```

## Mapeamento entre elementos do relatório e arquivos gerados

Todas as tabelas e figuras do relatório estão no **Apêndice D** (numeradas D.1, D.2, …) e são citadas nas Seções 3.1 e 4. Todos os arquivos abaixo são regenerados por `python run_all.py`.

### Figuras do relatório (Apêndice D)

| Elemento no relatório | Etapa | Arquivo gerado | Script gerador |
| --- | :---: | --- | --- |
| Figura D.1 – Sequência semanal dos níveis de alerta em Serra (2015–2025) | 1 | `results/figuras/e1_serie_serra.png` | `src/etapa1.py` |
| Figura D.2 – Mapa de calor município × ano da fração de semanas em nível ≥ 3 no ES | 1 | `results/figuras/e1_mapa_calor_nivel3.png` | `src/etapa1.py` |
| Figura D.3 – Mapas de calor das matrizes de transição (Serra, Vitória e ES) | 2 | `results/figuras/e2_mapa_calor_P.png` | `src/etapa2.py` |
| Figura D.4 – Distribuição estacionária $\pi$ versus frequência empírica de ocupação | 3 | `results/figuras/e3_pi_vs_empirica.png` | `src/etapa3.py` |
| Figura D.5 – Convergência $\|e_i\hat{P}^n - \pi\|_1$ em escala log e reta $C|\lambda_2|^n$ | 4 | `results/figuras/e4_convergencia.png` | `src/etapa4.py` |
| Figura D.6 – Histograma das durações no nível 4 versus distribuição geométrica | 5 | `results/figuras/e5_duracoes_nivel4.png` | `src/etapa5.py` |
| Figura D.7 – Probabilidade de absorção $B$ versus proporção empírica (IC 95%) | 6 | `results/figuras/e6_B_vs_empirico.png` | `src/etapa6.py` |
| Figura D.8 – Convergência da série de Neumann para a matriz fundamental $N$ | 6 | `results/figuras/e6_neumann.png` | `src/etapa6.py` |
| Figura D.9 – Probabilidade prevista de nível 4 em $h = 4$ e nível observado em 2024 | 7 | `results/figuras/e7_previsao_2024_h4.png` | `src/etapa7.py` |
| Figura D.10 – Distribuição estacionária $\pi_4$ versus população do Censo 2022 (IBGE) | 8 | `results/figuras/e8_pi4_populacao.png` | `src/etapa8.py` |
| Figura complementar (não incluída no relatório) – Curva de sobrevivência do nível 4 em escala log | 5 | `results/figuras/e5_sobrevivencia_nivel4.png` | `src/etapa5.py` |

### Tabelas do relatório (Apêndice D)

| Elemento no relatório | Etapa | Arquivo(s) gerado(s) | Script gerador |
| --- | :---: | --- | --- |
| Tabela D.1 – Conferência das 10 semanas sorteadas (semente 2026) no portal InfoDengue | 1 (Seç. 3.1) | `results/tabelas/e1_canal2_conferencia.csv`, `e1_canal2_sorteio.csv` | `src/etapa1.py` |
| Tabela D.2 – Síntese da auditoria dos dados congelados (Serra, Vitória e ES) | 1 | `results/e1_auditoria.csv`, `results/tabelas/e1_canal3_serra_anual.csv`, `e1_frac_nivel3.csv`, `e1_hashes.csv`, `e1_verificacoes.csv` | `src/etapa1.py` |
| Tabela D.3 – Matrizes de transição $\hat{P}$ e erros-padrão (Serra, Vitória e ES) | 2 | `results/tabelas/e2_C_*.csv`, `e2_P_*.csv`, `e2_EP_*.csv`, `e2_P_laplace_*.csv`, `e2_pi.csv`, `e2_assimetria.csv`, `e2_zeros.csv`, `e2_verificacoes.csv` | `src/etapa2.py` |
| Tabela D.4 – Distribuição estacionária $\pi$, empírica, iterações e primitividade | 3 | `results/tabelas/e3_pi_metodos.csv`, `e3_iteracoes_potencias.csv`, `e3_primitividade.csv`, `e3_pi_vs_empirica.csv`, `e3_verificacoes.csv` | `src/etapa3.py` |
| Tabela D.5 – Espectro, $|\lambda_2|$, meia-vida, $\kappa_1(V)$ e discrepância em $\hat{P}^{52}$ | 4 | `results/tabelas/e4_espectro.csv`, `e4_resumo.csv`, `e4_P52_*.csv`, `e4_curvas_convergencia.csv`, `e4_verificacoes.csv` | `src/etapa4.py` |
| Tabela D.6 – Permanência média teórica e corridas completas observadas | 5 | `results/tabelas/e5_permanencia.csv`, `e5_duracoes_nivel4.csv`, `e5_duracao_1.csv` | `src/etapa5.py` |
| Tabela D.7 – Matrizes de tempos médios de primeira passagem e retorno $M$ | 5 | `results/tabelas/e5_M_serra.csv`, `e5_M_vitoria.csv`, `e5_M_es.csv`, `e5_kac.csv` | `src/etapa5.py` |
| Tabela D.8 – Tempos teóricos ($m_{14}, m_{41}$) e empíricos de primeira passagem | 5 | `results/tabelas/e5_primeira_passagem_empirica.csv`, `e5_decomposicao_passagem.csv`, `e5_bootstrap_passagem.csv`, `e5_verificacoes.csv` | `src/etapa5.py` |
| Tabela D.9 – Cadeia absorvente: tempos até absorção, $B$ e episódios observados | 6 | `results/tabelas/e6_N_*.csv`, `e6_absorcao_nivel4.csv`, `e6_B.csv`, `e6_episodios.csv`, `e6_neumann.csv`, `e6_verificacoes.csv` | `src/etapa6.py` |
| Tabela D.10 – Desempenho preditivo fora da amostra (2023–2025) por horizonte e método | 7 | `results/tabelas/e7_previsao.csv`, `e7_P_treino_*.csv`, `e7_pi_treino.csv`, `e7_serie_2024_h4.csv`, `e7_verificacoes.csv` | `src/etapa7.py` |
| Tabela D.11 – Matrizes de transição do ES por semestre ($\hat{P}_A$ e $\hat{P}_B$) e teste $G^2$ | 8 | `results/tabelas/e8_C_A_es.csv`, `e8_C_B_es.csv`, `e8_P_A_es.csv`, `e8_P_B_es.csv`, `e8_gl_linhas.csv`, `e8_G2.csv`, `e8_A_anual_es.csv`, `e8_pi_anual.csv`, `e8_verificacoes.csv` | `src/etapa8.py` |
| Tabela D.12 – Comparação entre as cadeias de 1ª e 2ª ordem para Serra (BIC) | 8 | `results/tabelas/e8_ordem_bic.csv`, `e8_pi16_serra.csv`, `e8_pares_nao_observados.csv` | `src/etapa8.py` |
| Tabela D.13 – Os dez municípios elegíveis com maior $\pi_4$ | 8 | `results/tabelas/e8_top10_pi4.csv`, `e8_municipios.csv` | `src/etapa8.py` |

## Uso de Inteligência Artificial

Todo o uso de ferramentas de IA generativa ao longo do desenvolvimento está documentado de forma integral e verificável em [`IA_REGISTRO.md`](IA_REGISTRO.md) e no **Apêndice A** do relatório, com todos os trechos de código gerados ou substancialmente sugeridos por IA delimitados pelos comentários `# [IA] ...` e `# [/IA]`.
