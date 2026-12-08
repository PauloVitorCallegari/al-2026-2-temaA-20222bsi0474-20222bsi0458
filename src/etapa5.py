"""Etapa 5 – Quanto tempo se fica e quanto se demora a chegar?

Calcula, para Serra, para o município escolhido (Vitória) e para o ES agregado:

* permanência média teórica 1 / (1 - p_ii) comparada às durações observadas das
  corridas completas em cada nível (excluindo corridas censuradas);
* histograma empírico das durações no nível 4 comparado à distribuição
  geométrica implicada pelo modelo;
* matriz de tempos médios de primeira passagem M = (m_ij) por dois caminhos
  independentes: quatro sistemas lineares 3x3 e matriz fundamental
  Z = (I - P + 1*pi)^(-1);
* verificação da fórmula de Kac (m_jj = 1 / pi_j) com tolerância 10^-10;
* tempos empíricos de primeira passagem de 1 para 4 e de 4 para 1 comparados
  a m_14 e m_41.

Arquivos gerados
----------------
results/tabelas/e5_permanencia.csv                 permanência teórica x corridas observadas
results/tabelas/e5_duracoes_nivel4.csv             frequências observadas x geométrica (nível 4)
results/tabelas/e5_M_<recorte>.csv                 matriz M = (m_ij) (máx. 6 casas decimais)
results/tabelas/e5_kac.csv                         conferência da fórmula de Kac e sistemas x Z
results/tabelas/e5_primeira_passagem_empirica.csv  tempos empíricos 1->4 e 4->1 x m_14 e m_41
results/tabelas/e5_verificacoes.csv                verificações obrigatórias da etapa
results/figuras/e5_duracoes_nivel4.png             histograma nível 4 x geométrica (P&B)

Diagnóstico do ajuste (onde a cadeia de 1ª ordem falha; o modelo não é alterado):
results/tabelas/e5_duracao_1.csv                   Pr(D = 1) observada (IC de Wilson) x 1 - p_ii
results/tabelas/e5_decomposicao_passagem.csv       m_14 e m_41 = tempo restante em i + tempo após sair
results/tabelas/e5_bootstrap_passagem.csv          média empírica x séries simuladas pelo P̂ (rng 2026)
results/figuras/e5_sobrevivencia_nivel4.png        Pr(D >= d) no nível 4 x geométrica (escala log)

<recorte> ∈ {serra, vitoria, es}.

Uso:  python -m src.etapa5      (ou  python src/etapa5.py)
"""

# [IA] Gemini (Antigravity) – 07/12/2026 – Etapa 5: permanência, corridas, primeira passagem e fórmula de Kac
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # permite rodar como "python src/etapa5.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import dados
from src import etapa2
from src import markov as mk

TOL_VERIFICACAO = 1e-10
RECORTES = etapa2.RECORTES
PARES_EMPIRICOS = ((1, 4), (4, 1))


# ---------------------------------------------------------------------------
# 1. Estatísticas descritivas e agregação município a município
# ---------------------------------------------------------------------------

def resumo_amostra(valores: np.ndarray) -> dict[str, float | int]:
    """Quantidade, média, mediana e desvio-padrão amostral (ddof=1)."""
    arr = np.asarray(valores, dtype=float)
    n = int(len(arr))
    if n == 0:
        return {"n": 0, "media": np.nan, "mediana": np.nan, "dp": np.nan}
    dp = float(np.std(arr, ddof=1)) if n > 1 else np.nan
    return {
        "n": n,
        "media": float(np.mean(arr)),
        "mediana": float(np.median(arr)),
        "dp": dp,
    }


def extrair_empiricos_series(series: list[pd.DataFrame]) -> dict:
    """Extrai corridas completas e tempos de primeira passagem série a série.

    Cada série municipal é processada separadamente para que nenhuma corrida ou
    passagem atravesse a fronteira entre municípios diferentes. Também conta
    quantas ocorrências do nível de origem ficam censuradas (não alcançam o
    alvo antes do fim do segmento).
    """
    corridas_por_nivel = {k: [] for k in dados.NIVEIS}
    passagens = {par: [] for par in PARES_EMPIRICOS}
    censuradas = {par: 0 for par in PARES_EMPIRICOS}

    for serie in series:
        se = serie["SE"].to_numpy()
        niveis = serie["nivel"].to_numpy()

        corridas = mk.corridas_completas(se, niveis)
        for k in dados.NIVEIS:
            if len(corridas[k]) > 0:
                corridas_por_nivel[k].append(corridas[k])

        niveis_float = np.asarray(niveis, dtype=float)
        for i, j in PARES_EMPIRICOS:
            tempos = mk.primeira_passagem_empirica(se, niveis, i, j)
            if len(tempos) > 0:
                passagens[(i, j)].append(tempos)
            censuradas[(i, j)] += int(np.sum(niveis_float == i)) - len(tempos)

    corridas_concat = {
        k: (np.concatenate(v) if v else np.array([], dtype=int))
        for k, v in corridas_por_nivel.items()
    }
    passagens_concat = {
        par: (np.concatenate(v) if v else np.array([], dtype=int))
        for par, v in passagens.items()
    }
    return {
        "corridas": corridas_concat,
        "passagens": passagens_concat,
        "censuradas": censuradas,
    }


def coletar_empiricos(municipios: pd.DataFrame) -> dict[str, dict]:
    """Coleta corridas completas e tempos de primeira passagem para os três recortes."""
    series_por_mun = {
        int(g): dados.carregar_serie(int(g))
        for g in municipios["geocode"]
    }
    return {
        "serra": extrair_empiricos_series([series_por_mun[dados.SERRA]]),
        "vitoria": extrair_empiricos_series([series_por_mun[dados.ESCOLHIDO]]),
        "es": extrair_empiricos_series(list(series_por_mun.values())),
    }


# ---------------------------------------------------------------------------
# 2. Análise de um recorte
# ---------------------------------------------------------------------------

def analisar(P: np.ndarray, empiricos: dict) -> dict:
    """Calcula permanência, distribuição nível 4, M (2 caminhos), Kac e comparação empírica."""
    P = np.asarray(P, dtype=float)
    pi = mk.pi_sistema_linear(P)

    perm_teo = mk.permanencia_media(P)
    M_sistemas = mk.primeira_passagem_sistemas(P)
    M_Z = mk.primeira_passagem_Z(P, pi=pi)

    kac_teorico = 1.0 / pi
    erro_kac = np.abs(np.diag(M_sistemas) - kac_teorico)
    max_erro_kac = float(np.max(erro_kac))
    max_diff_M = float(np.max(np.abs(M_sistemas - M_Z)))

    return {
        "P": P,
        "pi": pi,
        "permanencia_teorica": perm_teo,
        "M_sistemas": M_sistemas,
        "M_Z": M_Z,
        "kac_teorico": kac_teorico,
        "erro_kac": erro_kac,
        "max_erro_kac": max_erro_kac,
        "max_diff_M": max_diff_M,
        "corridas": empiricos["corridas"],
        "passagens": empiricos["passagens"],
        "censuradas": empiricos.get("censuradas", {par: 0 for par in PARES_EMPIRICOS}),
    }


# ---------------------------------------------------------------------------
# 3. Tabelas e figura
# ---------------------------------------------------------------------------

def tabela_permanencia(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        for idx, nivel in enumerate(dados.NIVEIS):
            stats_obs = resumo_amostra(r["corridas"][nivel])
            teo = float(r["permanencia_teorica"][idx])
            # [IA] Claude Opus 5.5 (Claude Code) – 08/12/2026 – diferença registrada sem arredondar para zero:
            # quando nenhuma corrida censurada cai no nível, média observada = 1/(1 - p_ii) é uma
            # identidade do estimador de máxima verossimilhança, e a diferença fica no ruído (~1e-15).
            diff = stats_obs["media"] - teo
            # [/IA]
            linhas.append({
                "recorte": chave,
                "nivel": nivel,
                "p_ii": float(r["P"][idx, idx]),
                "permanencia_teorica": teo,
                "n_corridas": stats_obs["n"],
                "media_observada": stats_obs["media"],
                "mediana_observada": stats_obs["mediana"],
                "dp_observado": stats_obs["dp"],
                # [IA] Claude Opus 5.5 (Claude Code) – 08/12/2026 – DP da geométrica, para comparar a dispersão
                "dp_geometrico": float(np.sqrt(r["P"][idx, idx]) / (1.0 - r["P"][idx, idx])),
                # [/IA]
                "diferenca_obs_menos_teo": diff,
            })
    return pd.DataFrame(linhas)


def tabela_duracoes_nivel4(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        duracoes = np.asarray(r["corridas"][4], dtype=int)
        n_total = len(duracoes)
        p44 = float(r["P"][3, 3])
        d_max = int(duracoes.max()) if n_total > 0 else 1
        d_vals = np.arange(1, d_max + 1)
        pmf = mk.pmf_geometrica(p44, d_vals)
        contagens = np.bincount(duracoes, minlength=d_max + 1)[1:]

        for d, c_obs, prob in zip(d_vals, contagens, pmf):
            freq_obs = float(c_obs / n_total) if n_total > 0 else np.nan
            linhas.append({
                "recorte": chave,
                "duracao": int(d),
                "contagem_observada": int(c_obs),
                "freq_observada": freq_obs,
                "prob_geometrica": float(prob),
                "contagem_esperada": float(n_total * prob),
                "diferenca_freq": freq_obs - float(prob) if n_total > 0 else np.nan,
            })
    return pd.DataFrame(linhas)


def tabela_kac(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        for idx, nivel in enumerate(dados.NIVEIS):
            linhas.append({
                "recorte": chave,
                "nivel": nivel,
                "m_jj_sistemas": float(r["M_sistemas"][idx, idx]),
                "um_sobre_pi": float(r["kac_teorico"][idx]),
                "erro_abs_kac": float(r["erro_kac"][idx]),
                "max_diff_M_sistemas_Z": r["max_diff_M"],
            })
    return pd.DataFrame(linhas)


def tabela_primeira_passagem_empirica(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        for i, j in PARES_EMPIRICOS:
            stats_obs = resumo_amostra(r["passagens"][(i, j)])
            teo = float(r["M_sistemas"][i - 1, j - 1])
            linhas.append({
                "recorte": chave,
                "de": i,
                "para": j,
                "teorico_m_ij": teo,
                "n_observacoes": stats_obs["n"],
                "n_censuradas": int(r["censuradas"][(i, j)]),
                "media_observada": stats_obs["media"],
                "mediana_observada": stats_obs["mediana"],
                "dp_observado": stats_obs["dp"],
                "diferenca_obs_menos_teo": stats_obs["media"] - teo,
            })
    return pd.DataFrame(linhas)


def figura_duracoes_nivel4(df_dur: pd.DataFrame, resultados: dict[str, dict], caminho: Path) -> None:
    """Histograma das durações no nível 4 x distribuição geométrica (P&B, 300 DPI)."""
    fig, eixos = plt.subplots(1, len(resultados), figsize=(12.0, 3.9), sharey=True)

    for ax, (chave, r) in zip(eixos, resultados.items()):
        sub = df_dur[df_dur["recorte"] == chave]
        d = sub["duracao"].to_numpy()
        freq_obs = sub["freq_observada"].to_numpy()
        prob_geo = sub["prob_geometrica"].to_numpy()
        n_corr = len(r["corridas"][4])
        p44 = float(r["P"][3, 3])
        perm4 = float(r["permanencia_teorica"][3])

        ax.bar(
            d, freq_obs, width=0.8,
            color="0.80", edgecolor="black", linewidth=0.7,
            label="Corridas observadas",
        )
        ax.plot(
            d, prob_geo, color="black", linestyle="-", marker="o",
            markersize=3.2 if len(d) <= 35 else 2.2,
            markevery=1 if len(d) <= 35 else 2,
            linewidth=1.2, label="Geométrica do modelo",
        )
        ax.set_xlabel("Duração da corrida no nível 4 (semanas)")
        ax.set_title(
            f"{RECORTES[chave]} (n = {n_corr}; p̂₄₄ = {p44:.3f}; média teo. = {perm4:.1f})",
            fontsize=8.8,
        )
        ax.set_xlim(0.2, max(d) + 0.8)
        ax.grid(axis="y", color="0.85", linewidth=0.6)
        ax.set_axisbelow(True)

    eixos[0].set_ylabel("Frequência relativa / probabilidade")
    eixos[-1].legend(frameon=True, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Verificações obrigatórias
# ---------------------------------------------------------------------------

def montar_verificacoes(resultados: dict[str, dict]) -> pd.DataFrame:
    itens = []
    for chave, r in resultados.items():
        nome = RECORTES[chave]
        itens.append((
            f"{nome}: fórmula de Kac (m_jj = 1/π_j) satisfeita até {TOL_VERIFICACAO:g}",
            r["max_erro_kac"] <= TOL_VERIFICACAO,
            f"máx |m_jj - 1/π_j| = {r['max_erro_kac']:.2e}",
        ))
        itens.append((
            f"{nome}: concordância entre M por sistemas 3×3 e por matriz fundamental Z até {TOL_VERIFICACAO:g}",
            r["max_diff_M"] <= TOL_VERIFICACAO,
            f"máx |M_sis - M_Z| = {r['max_diff_M']:.2e}",
        ))
        pos_ok = bool(np.all(r["permanencia_teorica"] > 0) and np.all(r["M_sistemas"] > 0))
        itens.append((
            f"{nome}: permanências médias e entradas de M estritamente positivas",
            pos_ok,
            f"mín permanência = {r['permanencia_teorica'].min():.4f}; mín M = {r['M_sistemas'].min():.4f}",
        ))
    return pd.DataFrame(itens, columns=["verificacao", "ok", "detalhe"])
# [/IA]


# [IA] Claude Opus 5.5 (Claude Code) – 08/12/2026 – Etapa 5: diagnóstico de onde a cadeia de 1ª ordem se ajusta mal
# ---------------------------------------------------------------------------
# 5. Diagnóstico do ajuste
# ---------------------------------------------------------------------------
# O modelo NÃO é alterado aqui. As funções abaixo medem onde a cadeia
# homogênea de 1ª ordem deixa de descrever os dados:
#   * corridas de 1 semana (a geométrica prevê Pr(D = 1) = 1 - p_ii);
#   * dispersão das corridas (DP da geométrica = sqrt(p_ii) / (1 - p_ii));
#   * curva de sobrevivência Pr(D >= d) do nível 4 contra p_44^(d-1);
#   * decomposição m_ij = 1/(1 - p_ii) + sum_{k != i, j} p_ik/(1 - p_ii) m_kj
#     (tempo restante em i + tempo após sair de i), teórica e empírica;
#   * bootstrap paramétrico: a média empírica de primeira passagem é
#     compatível com séries simuladas pelo próprio P̂?

N_BOOTSTRAP = 1000
RECORTES_BOOTSTRAP = ("serra", "vitoria")


def series_por_recorte(municipios: pd.DataFrame) -> dict[str, list[pd.DataFrame]]:
    """Séries tratadas de cada recorte (o ES é a lista das 78 séries municipais)."""
    todas = {int(g): dados.carregar_serie(int(g)) for g in municipios["geocode"]}
    return {
        "serra": [todas[dados.SERRA]],
        "vitoria": [todas[dados.ESCOLHIDO]],
        "es": list(todas.values()),
    }


def tabela_duracao_1(resultados: dict[str, dict]) -> pd.DataFrame:
    """Fração de corridas completas com 1 semana x Pr(D = 1) = 1 - p_ii, com IC de Wilson 95%."""
    linhas = []
    for chave, r in resultados.items():
        for idx, nivel in enumerate(dados.NIVEIS):
            duracoes = np.asarray(r["corridas"][nivel], dtype=int)
            n = len(duracoes)
            k = int(np.sum(duracoes == 1))
            prob_geo = 1.0 - float(r["P"][idx, idx])
            ic_inf, ic_sup = mk.ic_wilson(k, n) if n > 0 else (np.nan, np.nan)
            linhas.append({
                "recorte": chave,
                "nivel": nivel,
                "n_corridas": n,
                "n_duracao_1": k,
                "freq_observada": k / n if n > 0 else np.nan,
                "ic95_inf": ic_inf,
                "ic95_sup": ic_sup,
                "prob_geometrica": prob_geo,
                "geometrica_dentro_ic": bool(ic_inf <= prob_geo <= ic_sup) if n > 0 else None,
            })
    return pd.DataFrame(linhas)


def sobrevivencia_empirica(duracoes, d_vals) -> np.ndarray:
    """Pr(D >= d) estimada pela fração de corridas com duração >= d."""
    duracoes = np.asarray(duracoes, dtype=int)
    return np.array([np.mean(duracoes >= d) for d in d_vals])


def figura_sobrevivencia_nivel4(resultados: dict[str, dict], caminho: Path) -> None:
    """Sobrevivência das corridas no nível 4 x geométrica, em escala log (P&B, 300 DPI).

    Na escala log, a geométrica Pr(D >= d) = p_44^(d-1) é uma reta; desvios
    da reta mostram onde a hipótese de 1ª ordem falha. Funciona também com
    poucas corridas, ao contrário do histograma.
    """
    fig, eixos = plt.subplots(1, len(resultados), figsize=(12.0, 3.9), sharey=True)
    for ax, (chave, r) in zip(eixos, resultados.items()):
        duracoes = np.asarray(r["corridas"][4], dtype=int)
        p44 = float(r["P"][3, 3])
        d_vals = np.arange(1, int(duracoes.max()) + 1)
        ax.step(d_vals, sobrevivencia_empirica(duracoes, d_vals), where="post",
                color="black", linewidth=1.3, label="Corridas observadas")
        ax.plot(d_vals, p44 ** (d_vals - 1), color="black", linestyle="--",
                linewidth=1.1, label="Geométrica do modelo")
        ax.set_yscale("log")
        ax.set_xlabel("Duração d da corrida no nível 4 (semanas)")
        ax.set_title(f"{RECORTES[chave]} (n = {len(duracoes)}; p̂₄₄ = {p44:.3f})", fontsize=8.8)
        ax.grid(color="0.85", linewidth=0.6, which="both")
        ax.set_axisbelow(True)
    eixos[0].set_ylabel("Pr(duração ≥ d)")
    eixos[-1].legend(frameon=True, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


def decompor_m_teorico(P: np.ndarray, M: np.ndarray, i: int, j: int) -> tuple[float, float]:
    """m_ij = 1/(1 - p_ii) + sum_{k != i, j} p_ik/(1 - p_ii) m_kj (níveis i, j em 1..4).

    Vem da equação de primeira passagem m_ij = 1 + sum_{k != j} p_ik m_kj,
    isolando o termo k = i. A 1ª parcela é o tempo médio até sair de i
    (incluindo o passo de saída); a 2ª, o tempo médio de lá até j.
    """
    a, b = i - 1, j - 1
    saida = 1.0 - P[a, a]
    restante = 1.0 / saida
    apos = sum(P[a, k] / saida * M[k, b] for k in range(P.shape[0]) if k not in (a, b))
    return float(restante), float(apos)


def decompor_passagem_empirica(se, niveis, i: int, j: int) -> tuple[np.ndarray, np.ndarray]:
    """Separa cada tempo empírico de i a j em (tempo até sair de i) + (tempo após sair).

    Usa exatamente as mesmas observações de mk.primeira_passagem_empirica
    (cada semana em i que alcança j dentro do segmento): a soma das duas
    parcelas reproduz, observação a observação, aqueles tempos.
    """
    restante, apos = [], []
    for seg in mk.segmentos(se, niveis):
        proximo_j, proxima_saida = None, None
        for t in range(len(seg) - 1, -1, -1):
            if seg[t] == i and proximo_j is not None:
                # como j != i, há uma saída de i em ou antes de proximo_j
                restante.append(proxima_saida - t)
                apos.append(proximo_j - proxima_saida)
            if seg[t] == j:
                proximo_j = t
            if seg[t] != i:
                proxima_saida = t
    return np.array(restante, dtype=int), np.array(apos, dtype=int)


def tabela_decomposicao(resultados: dict[str, dict], series: dict[str, list[pd.DataFrame]]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        for i, j in PARES_EMPIRICOS:
            teo_rest, teo_apos = decompor_m_teorico(r["P"], r["M_sistemas"], i, j)
            partes = [decompor_passagem_empirica(s["SE"].to_numpy(), s["nivel"].to_numpy(), i, j)
                      for s in series[chave]]
            emp_rest = np.concatenate([p[0] for p in partes])
            emp_apos = np.concatenate([p[1] for p in partes])
            linhas.append({
                "recorte": chave,
                "de": i,
                "para": j,
                "n_observacoes": len(emp_rest),
                "teorico_restante_em_i": teo_rest,
                "empirico_restante_em_i": float(emp_rest.mean()) if len(emp_rest) else np.nan,
                "teorico_apos_sair_de_i": teo_apos,
                "empirico_apos_sair_de_i": float(emp_apos.mean()) if len(emp_apos) else np.nan,
                "teorico_total_m_ij": float(r["M_sistemas"][i - 1, j - 1]),
                "empirico_total": float((emp_rest + emp_apos).mean()) if len(emp_rest) else np.nan,
            })
    return pd.DataFrame(linhas)


def posicoes_segmentos(se, niveis) -> list[np.ndarray]:
    """Posições (no array da série) de cada segmento, pela mesma regra de mk.segmentos."""
    idx = np.array([mk.indice_semana(s) for s in se], dtype=int)
    niveis = np.asarray(niveis, dtype=float)
    segmentos, atual, anterior = [], [], None
    for pos in np.argsort(idx, kind="stable"):
        if np.isnan(niveis[pos]):
            anterior = None
            continue
        if anterior is None or idx[pos] - anterior != 1:
            if atual:
                segmentos.append(np.array(atual))
            atual = []
        atual.append(pos)
        anterior = idx[pos]
    if atual:
        segmentos.append(np.array(atual))
    return segmentos


def simular_niveis(P: np.ndarray, niveis, segmentos: list[np.ndarray],
                   rng: np.random.Generator) -> np.ndarray:
    """Série simulada pela cadeia P com os mesmos segmentos (lacunas nos mesmos
    lugares) e o mesmo nível observado no início de cada segmento."""
    acumulada = np.cumsum(np.asarray(P, dtype=float), axis=1)
    acumulada[:, -1] = 1.0
    simulado = np.full(len(niveis), np.nan)
    for seg in segmentos:
        estado = int(niveis[seg[0]])
        simulado[seg[0]] = estado
        for pos, u in zip(seg[1:], rng.random(len(seg) - 1)):
            estado = int(np.searchsorted(acumulada[estado - 1], u, side="right")) + 1
            simulado[pos] = estado
    return simulado


def bootstrap_passagem(P: np.ndarray, serie: pd.DataFrame, n_rep: int,
                       rng: np.random.Generator) -> dict[tuple[int, int], np.ndarray]:
    """Média empírica de primeira passagem em n_rep séries simuladas pelo próprio P̂.

    Mostra a distribuição do estimador empírico SE o modelo fosse verdadeiro,
    com o mesmo tamanho de série, as mesmas lacunas e a mesma regra de
    censura. Se a média observada cai fora dela, a diferença não é só ruído.
    Uma réplica em que a série simulada nunca vai de i a j fica como NaN e é
    excluída dos quantis (o total excluído vai para n_replicas_validas).
    """
    se = serie["SE"].to_numpy()
    niveis = serie["nivel"].to_numpy(dtype=float)
    segmentos = posicoes_segmentos(se, niveis)
    medias = {par: np.full(n_rep, np.nan) for par in PARES_EMPIRICOS}
    for b in range(n_rep):
        simulado = simular_niveis(P, niveis, segmentos, rng)
        for i, j in PARES_EMPIRICOS:
            tempos = mk.primeira_passagem_empirica(se, simulado, i, j)
            if len(tempos) > 0:
                medias[(i, j)][b] = tempos.mean()
    return medias


def tabela_bootstrap(resultados: dict[str, dict], series: dict[str, list[pd.DataFrame]],
                     n_rep: int = N_BOOTSTRAP) -> pd.DataFrame:
    rng = np.random.default_rng(dados.SEMENTE)
    linhas = []
    for chave in RECORTES_BOOTSTRAP:
        r = resultados[chave]
        medias = bootstrap_passagem(r["P"], series[chave][0], n_rep, rng)
        for i, j in PARES_EMPIRICOS:
            sim = medias[(i, j)][~np.isnan(medias[(i, j)])]
            obs = float(np.mean(r["passagens"][(i, j)]))
            q_inf, q_sup = np.quantile(sim, [0.025, 0.975])
            linhas.append({
                "recorte": chave,
                "de": i,
                "para": j,
                "teorico_m_ij": float(r["M_sistemas"][i - 1, j - 1]),
                "media_observada": obs,
                "n_replicas": n_rep,
                "n_replicas_validas": len(sim),
                "media_simulada": float(sim.mean()),
                "q025_simulado": float(q_inf),
                "q975_simulado": float(q_sup),
                "observado_dentro_95": bool(q_inf <= obs <= q_sup),
            })
    return pd.DataFrame(linhas)


def montar_verificacoes_diagnostico(df_decomp: pd.DataFrame, resultados: dict[str, dict]) -> pd.DataFrame:
    itens = []
    for _, d in df_decomp.iterrows():
        nome = f"{RECORTES[d['recorte']]} m_{d['de']}{d['para']}"
        erro_teo = abs(d["teorico_restante_em_i"] + d["teorico_apos_sair_de_i"] - d["teorico_total_m_ij"])
        itens.append((
            f"{nome}: decomposição teórica soma m_ij até {TOL_VERIFICACAO:g}",
            erro_teo <= TOL_VERIFICACAO,
            f"|restante + após - m_ij| = {erro_teo:.2e}",
        ))
        media_emp = float(np.mean(resultados[d["recorte"]]["passagens"][(d["de"], d["para"])]))
        erro_emp = abs(d["empirico_total"] - media_emp)
        itens.append((
            f"{nome}: decomposição empírica reproduz a média empírica de primeira passagem",
            erro_emp <= TOL_VERIFICACAO and d["n_observacoes"] == len(resultados[d["recorte"]]["passagens"][(d["de"], d["para"])]),
            f"|restante + após - média| = {erro_emp:.2e}; n = {d['n_observacoes']}",
        ))
    return pd.DataFrame(itens, columns=["verificacao", "ok", "detalhe"])


def diagnosticar(resultados: dict[str, dict], municipios: pd.DataFrame,
                 tab: Path, fig: Path) -> pd.DataFrame:
    """Gera tabelas e figura de diagnóstico e devolve as verificações correspondentes."""
    series = series_por_recorte(municipios)
    df_d1 = tabela_duracao_1(resultados)
    df_decomp = tabela_decomposicao(resultados, series)
    df_boot = tabela_bootstrap(resultados, series)

    df_d1.to_csv(tab / "e5_duracao_1.csv", index=False, float_format="%.6f")
    df_decomp.to_csv(tab / "e5_decomposicao_passagem.csv", index=False, float_format="%.6f")
    df_boot.to_csv(tab / "e5_bootstrap_passagem.csv", index=False, float_format="%.6f")
    figura_sobrevivencia_nivel4(resultados, fig / "e5_sobrevivencia_nivel4.png")

    print("  Diagnóstico do ajuste:")
    for _, d in df_d1.iterrows():
        print(f"    {RECORTES[d['recorte']]} nível {d['nivel']}: Pr(D=1) obs. {d['freq_observada']:.3f} "
              f"[{d['ic95_inf']:.3f}; {d['ic95_sup']:.3f}] x geom. {d['prob_geometrica']:.3f} (n = {d['n_corridas']})")
    for _, d in df_decomp.iterrows():
        print(f"    {RECORTES[d['recorte']]} m_{d['de']}{d['para']}: restante em i {d['empirico_restante_em_i']:.2f} "
              f"(teo. {d['teorico_restante_em_i']:.2f}) + após sair {d['empirico_apos_sair_de_i']:.2f} "
              f"(teo. {d['teorico_apos_sair_de_i']:.2f})")
    for _, b in df_boot.iterrows():
        print(f"    {RECORTES[b['recorte']]} m_{b['de']}{b['para']}: obs. {b['media_observada']:.2f}; "
              f"simulado 95% [{b['q025_simulado']:.2f}; {b['q975_simulado']:.2f}]")
    return montar_verificacoes_diagnostico(df_decomp, resultados)
# [/IA]


# [IA] Gemini (Antigravity) – 07/12/2026 – Etapa 5 (continuação): execução
# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------

def main() -> None:
    dados.garantir_pastas()
    tab, fig = dados.DIR_TABELAS, dados.DIR_FIGURAS
    print("Etapa 5 – permanência, corridas e tempos médios de primeira passagem")

    municipios = dados.ler_municipios()
    contagens = etapa2.contagens_todos(municipios)
    matrizes_C = {
        "serra": contagens[dados.SERRA],
        "vitoria": contagens[dados.ESCOLHIDO],
        "es": etapa2.agregar(contagens),
    }
    empiricos = coletar_empiricos(municipios)
    resultados = {
        chave: analisar(mk.estimar_P(C), empiricos[chave])
        for chave, C in matrizes_C.items()
    }

    for chave, r in resultados.items():
        etapa2.matriz_df(r["M_sistemas"]).to_csv(
            tab / f"e5_M_{chave}.csv", float_format="%.6f"
        )

    df_perm = tabela_permanencia(resultados)
    df_dur = tabela_duracoes_nivel4(resultados)
    df_kac = tabela_kac(resultados)
    df_emp = tabela_primeira_passagem_empirica(resultados)

    # [IA] Claude Opus 5.5 (Claude Code) – 08/12/2026 – formato por coluna: valores com 10 casas
    # (concordam entre métodos) e erros em notação científica curta (mostram a ordem de grandeza;
    # erros de arredondamento ~1e-15 variam entre máquinas e não são reprodutíveis dígito a dígito)
    df_perm_csv = df_perm.copy()
    df_perm_csv["diferenca_obs_menos_teo"] = df_perm_csv["diferenca_obs_menos_teo"].map("{:.2e}".format)
    df_kac_csv = df_kac.copy()
    for coluna in ("m_jj_sistemas", "um_sobre_pi"):
        df_kac_csv[coluna] = df_kac_csv[coluna].map("{:.10f}".format)
    for coluna in ("erro_abs_kac", "max_diff_M_sistemas_Z"):
        df_kac_csv[coluna] = df_kac_csv[coluna].map("{:.2e}".format)
    df_perm_csv.to_csv(tab / "e5_permanencia.csv", index=False, float_format="%.6f")
    df_kac_csv.to_csv(tab / "e5_kac.csv", index=False)
    # [/IA]
    df_dur.to_csv(tab / "e5_duracoes_nivel4.csv", index=False, float_format="%.6f")
    df_emp.to_csv(tab / "e5_primeira_passagem_empirica.csv", index=False, float_format="%.6f")
    figura_duracoes_nivel4(df_dur, resultados, fig / "e5_duracoes_nivel4.png")

    for chave, r in resultados.items():
        M = r["M_sistemas"]
        t14 = resumo_amostra(r["passagens"][(1, 4)])
        t41 = resumo_amostra(r["passagens"][(4, 1)])
        print(
            f"  {RECORTES[chave]}: perm. teo. = {np.round(r['permanencia_teorica'], 2)}; "
            f"m_14 = {M[0, 3]:.2f} (emp. {t14['media']:.2f}, n={t14['n']}, cens={r['censuradas'][(1, 4)]}); "
            f"m_41 = {M[3, 0]:.2f} (emp. {t41['media']:.2f}, n={t41['n']}, cens={r['censuradas'][(4, 1)]})"
        )

    # [IA] Claude Opus 5.5 (Claude Code) – 08/12/2026 – inclui o diagnóstico do ajuste
    verificacoes_diag = diagnosticar(resultados, municipios, tab, fig)
    verificacoes = pd.concat([montar_verificacoes(resultados), verificacoes_diag], ignore_index=True)
    # [/IA]
    verificacoes.to_csv(tab / "e5_verificacoes.csv", index=False)
    for _, v in verificacoes.iterrows():
        print(f"  [{'OK' if v['ok'] else 'FALHOU'}] {v['verificacao']} – {v['detalhe']}")
    if not verificacoes["ok"].all():
        raise RuntimeError(
            "Verificações obrigatórias da Etapa 5 falharam:\n"
            + "\n".join(verificacoes.loc[~verificacoes["ok"], "verificacao"])
        )


if __name__ == "__main__":
    main()
# [/IA]
