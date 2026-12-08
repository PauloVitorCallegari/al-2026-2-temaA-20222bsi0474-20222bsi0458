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
            diff = stats_obs["media"] - teo
            if pd.notna(diff) and abs(diff) < 1e-12:
                diff = 0.0
            linhas.append({
                "recorte": chave,
                "nivel": nivel,
                "p_ii": float(r["P"][idx, idx]),
                "permanencia_teorica": teo,
                "n_corridas": stats_obs["n"],
                "media_observada": stats_obs["media"],
                "mediana_observada": stats_obs["mediana"],
                "dp_observado": stats_obs["dp"],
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

    df_perm.to_csv(tab / "e5_permanencia.csv", index=False, float_format="%.6f")
    df_dur.to_csv(tab / "e5_duracoes_nivel4.csv", index=False, float_format="%.6f")
    df_kac.to_csv(tab / "e5_kac.csv", index=False)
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

    verificacoes = montar_verificacoes(resultados)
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
