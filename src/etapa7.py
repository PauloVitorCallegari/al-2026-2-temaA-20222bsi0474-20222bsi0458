"""Etapa 7 – A matriz prevê bem o que não viu?

Avalia previsões fora da amostra para Serra e para o município escolhido
(Vitória), com separação temporal rigorosa:

* treino (2015–2022): estima P̂_treino e pi_treino usando exclusivamente
  transições de 2015 a 2022 (sem vazamento de 2023–2025);
* teste (2023–2025): para cada semana t e horizonte h ∈ {1, 4, 8}, compara a
  cadeia de Markov (p_t = e_{X_t} P̂_treino^h) com persistência (p_t = e_{X_t})
  e climatologia (p_t = pi_treino), pela pontuação de Brier multicategoria e
  pela pontuação logarítmica com piso 10^-6;
* série de 2024 em h = 4: probabilidade prevista de nível 4 alinhada pela
  semana-alvo t+4 contra o nível observado.

Arquivos gerados
----------------
results/tabelas/e7_previsao.csv             Brier e log-score (município x horizonte x método)
results/tabelas/e7_P_treino_serra.csv       P̂_treino de Serra (2015–2022)
results/tabelas/e7_P_treino_vitoria.csv     P̂_treino de Vitória (2015–2022)
results/tabelas/e7_pi_treino.csv            pi_treino de Serra e Vitória
results/tabelas/e7_serie_2024_h4.csv        previsão de nível 4 (h = 4) x observado em 2024
results/tabelas/e7_verificacoes.csv         verificações obrigatórias da etapa
results/figuras/e7_previsao_2024_h4.png     gráfico de 2024 (h = 4, P&B, 300 DPI)

Uso:  python -m src.etapa7      (ou  python src/etapa7.py)
"""

# [IA] Gemini 4 Neon (Antigravity) – 07/12/2026 – Etapa 7: previsão fora da amostra (2015–2022 x 2023–2025), Brier, log-score e gráfico de 2024
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # permite rodar como "python src/etapa7.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import dados
from src import etapa2
from src import markov as mk

ANO_FIM_TREINO = 2022
ANO_INICIO_TESTE = 2023
MAX_SE_TREINO = 202252
MIN_SE_TESTE = 202301
ANO_GRAFICO = 2024
HORIZONTES = (1, 4, 8)
PISO_LOG = 1e-6
TOL_SOMA = 1e-12
RECORTES_E7 = {"serra": ("Serra", dados.SERRA), "vitoria": ("Vitória", dados.ESCOLHIDO)}


# ---------------------------------------------------------------------------
# 1. Separação temporal e previsões
# ---------------------------------------------------------------------------

def separar_treino_teste(
    serie: pd.DataFrame,
    ano_fim_treino: int = ANO_FIM_TREINO,
    ano_inicio_teste: int = ANO_INICIO_TESTE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa a série em treino (<= ano_fim_treino) e teste (>= ano_inicio_teste)."""
    anos = serie["SE"] // 100
    treino = serie[anos <= ano_fim_treino].reset_index(drop=True)
    teste = serie[anos >= ano_inicio_teste].reset_index(drop=True)
    return treino, teste


def previsoes_metodos(
    P_treino: np.ndarray,
    pi_treino: np.ndarray,
    x_origem: np.ndarray,
    h: int,
) -> dict[str, np.ndarray]:
    """Gera matrizes de previsão (T x 4) para Markov, persistência e climatologia."""
    n_estados = P_treino.shape[0]
    x_orig = np.asarray(x_origem, dtype=int)
    return {
        "markov": mk.prever(P_treino, x_orig, h),
        "persistencia": np.eye(n_estados, dtype=float)[x_orig - 1],
        "climatologia": np.tile(np.asarray(pi_treino, dtype=float), (len(x_orig), 1)),
    }


def extrair_serie_ano_h(
    teste: pd.DataFrame,
    P_treino: np.ndarray,
    h: int = 4,
    ano_alvo: int = ANO_GRAFICO,
) -> pd.DataFrame:
    """Alinha previsões de nível 4 em horizonte h pela semana-alvo (t+h) dentro de ano_alvo."""
    se_orig, x_orig, x_alvo = mk.pares_horizonte(teste["SE"], teste["nivel"], h)
    probs = mk.prever(P_treino, x_orig, h)

    idx_para_se = {mk.indice_semana(int(s)): int(s) for s in teste["SE"]}
    se_para_data = dict(zip(teste["SE"].astype(int), teste["data_iniSE"].astype(str)))

    linhas = []
    for s0, x0, xh, prob in zip(se_orig, x_orig, x_alvo, probs):
        se_alvo = idx_para_se[mk.indice_semana(int(s0)) + h]
        if se_alvo // 100 != ano_alvo:
            continue
        linhas.append({
            "se_origem": int(s0),
            "se_alvo": int(se_alvo),
            "data_alvo": se_para_data[se_alvo],
            "nivel_origem": int(x0),
            "prob_nivel4_h4": float(prob[3]),
            "nivel_observado": int(xh),
        })
    colunas = [
        "se_origem", "se_alvo", "data_alvo",
        "nivel_origem", "prob_nivel4_h4", "nivel_observado",
    ]
    return pd.DataFrame(linhas, columns=colunas).sort_values("se_alvo").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Análise completa de um município
# ---------------------------------------------------------------------------

def analisar(
    serie: pd.DataFrame,
    horizontes: tuple[int, ...] = HORIZONTES,
    piso_log: float = PISO_LOG,
) -> dict:
    """Treina em 2015–2022 e avalia Markov, persistência e climatologia em 2023–2025."""
    treino, teste = separar_treino_teste(serie)

    # Estimação usa exclusivamente dados de treino
    C_treino = mk.contar_transicoes(treino["SE"], treino["nivel"])
    P_treino = mk.estimar_P(C_treino)
    pi_treino = mk.pi_sistema_linear(P_treino)

    avaliacoes = []
    max_desvio_soma = 0.0
    min_prob = float("inf")

    for h in horizontes:
        _, x_orig, x_alvo = mk.pares_horizonte(teste["SE"], teste["nivel"], h)
        preds = previsoes_metodos(P_treino, pi_treino, x_orig, h)
        for metodo, p in preds.items():
            desvio = float(np.max(np.abs(p.sum(axis=1) - 1.0))) if len(p) else 0.0
            max_desvio_soma = max(max_desvio_soma, desvio)
            if len(p):
                min_prob = min(min_prob, float(p.min()))
            avaliacoes.append({
                "horizonte": int(h),
                "metodo": metodo,
                "n_pares": int(len(x_alvo)),
                "brier": mk.brier(p, x_alvo),
                "log_score": mk.log_score(p, x_alvo, piso=piso_log),
            })

    serie_2024 = extrair_serie_ano_h(teste, P_treino, h=4, ano_alvo=ANO_GRAFICO)

    return {
        "treino_se_min": int(treino["SE"].min()),
        "treino_se_max": int(treino["SE"].max()),
        "teste_se_min": int(teste["SE"].min()),
        "teste_se_max": int(teste["SE"].max()),
        "n_semanas_treino": int(len(treino)),
        "n_transicoes_treino": int(C_treino.sum()),
        "C_treino": C_treino,
        "P_treino": P_treino,
        "pi_treino": pi_treino,
        "avaliacoes": pd.DataFrame(avaliacoes),
        "serie_2024_h4": serie_2024,
        "max_desvio_soma": max_desvio_soma,
        "min_prob": min_prob,
    }


# ---------------------------------------------------------------------------
# 3. Tabelas e figura
# ---------------------------------------------------------------------------

def tabela_previsao(resultados: dict[str, dict]) -> pd.DataFrame:
    partes = [r["avaliacoes"].assign(recorte=chave) for chave, r in resultados.items()]
    cols = ["recorte", "horizonte", "metodo", "n_pares", "brier", "log_score"]
    return pd.concat(partes, ignore_index=True)[cols]


def tabela_pi_treino(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        linhas.append({
            "recorte": chave,
            "n_semanas_treino": r["n_semanas_treino"],
            "n_transicoes_treino": r["n_transicoes_treino"],
            **{f"pi_{k}": float(v) for k, v in zip(dados.NIVEIS, r["pi_treino"])},
        })
    return pd.DataFrame(linhas)


def tabela_serie_2024(resultados: dict[str, dict]) -> pd.DataFrame:
    partes = [r["serie_2024_h4"].assign(recorte=chave) for chave, r in resultados.items()]
    cols = ["recorte", "se_origem", "se_alvo", "data_alvo",
            "nivel_origem", "prob_nivel4_h4", "nivel_observado"]
    return pd.concat(partes, ignore_index=True)[cols]


def figura_previsao_2024(resultados: dict[str, dict], caminho: Path) -> None:
    """Gráfico de 2024 (h = 4): prob. prevista de nível 4 e nível observado (P&B, 300 DPI)."""
    fig, eixos = plt.subplots(len(resultados), 1, figsize=(10.5, 5.8), sharex=True)
    if len(resultados) == 1:
        eixos = [eixos]

    for ax, (chave, r) in zip(eixos, resultados.items()):
        df = r["serie_2024_h4"]
        datas = pd.to_datetime(df["data_alvo"])
        probs = df["prob_nivel4_h4"].to_numpy()
        obs = df["nivel_observado"].to_numpy()
        nome = RECORTES_E7[chave][0]

        # Sombreia semanas em que o nível observado foi 4 (alerta vermelho)
        for d, niv in zip(datas, obs):
            if niv == 4:
                ax.axvspan(d, d + pd.Timedelta(days=7), color="0.90", zorder=0)

        l1, = ax.plot(
            datas, probs, color="black", linestyle="-", marker="o",
            markersize=3.2, linewidth=1.3, label="Pr prevista de nível 4 (h = 4)",
        )
        ax.set_ylim(-0.04, 1.04)
        ax.set_ylabel("Probabilidade prevista (nível 4)")
        ax.grid(axis="y", color="0.85", linewidth=0.6)
        ax.set_axisbelow(True)

        ax_dir = ax.twinx()
        l2, = ax_dir.step(
            datas, obs, where="post", color="0.30", linestyle="--",
            linewidth=1.3, label="Nível observado na semana-alvo",
        )
        ax_dir.set_yticks(list(dados.NIVEIS), [f"{k} – {dados.CORES[k]}" for k in dados.NIVEIS])
        ax_dir.set_ylim(0.5, 4.5)
        ax_dir.set_ylabel("Nível observado")

        ax.set_title(f"{nome} – 2024 (faixas sombreadas: semanas observadas em nível 4)", fontsize=10)
        if ax is eixos[0]:
            ax.legend([l1, l2], [l1.get_label(), l2.get_label()],
                      loc="upper right", frameon=True, fontsize=8.5)

    eixos[-1].set_xlabel("Semana-alvo em 2024 (data de início)")
    eixos[-1].xaxis.set_major_locator(mdates.MonthLocator())
    eixos[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    plt.setp(eixos[-1].get_xticklabels(), rotation=30, ha="right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Verificações obrigatórias
# ---------------------------------------------------------------------------

def montar_verificacoes(resultados: dict[str, dict]) -> pd.DataFrame:
    itens = []
    for chave, r in resultados.items():
        nome = RECORTES_E7[chave][0]
        itens.append((
            f"{nome}: P̂_treino (2015–2022) é estocástica (tol. {TOL_SOMA:g})",
            mk.eh_estocastica(r["P_treino"], tol=TOL_SOMA),
            f"mín = {r['P_treino'].min():.3g}; máx |linha - 1| = "
            f"{float(np.max(np.abs(r['P_treino'].sum(axis=1) - 1.0))):.1e}",
        ))
        pi_ok = bool(np.all(r["pi_treino"] > 0) and abs(r["pi_treino"].sum() - 1.0) <= TOL_SOMA)
        itens.append((
            f"{nome}: π_treino > 0 e soma 1 (tol. {TOL_SOMA:g})",
            pi_ok,
            f"mín π = {r['pi_treino'].min():.6f}; |soma - 1| = {abs(r['pi_treino'].sum() - 1.0):.1e}",
        ))
        sem_vazamento = (
            r["treino_se_max"] <= MAX_SE_TREINO
            and r["teste_se_min"] >= MIN_SE_TESTE
            and r["treino_se_max"] < r["teste_se_min"]
        )
        itens.append((
            f"{nome}: separação temporal sem vazamento (treino <= {MAX_SE_TREINO} e teste >= {MIN_SE_TESTE})",
            bool(sem_vazamento),
            f"treino {r['treino_se_min']}..{r['treino_se_max']} ({r['n_transicoes_treino']} trans.); "
            f"teste {r['teste_se_min']}..{r['teste_se_max']}",
        ))
        prev_ok = bool(r["max_desvio_soma"] <= TOL_SOMA and r["min_prob"] >= -TOL_SOMA)
        itens.append((
            f"{nome}: todas as previsões (3 métodos × 3 horizontes) somam 1 e são >= 0 (tol. {TOL_SOMA:g})",
            prev_ok,
            f"máx |soma - 1| = {r['max_desvio_soma']:.1e}; mín prob. = {r['min_prob']:.3g}",
        ))
    return pd.DataFrame(itens, columns=["verificacao", "ok", "detalhe"])


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------

def main() -> None:
    dados.garantir_pastas()
    tab, fig = dados.DIR_TABELAS, dados.DIR_FIGURAS
    print("Etapa 7 – previsão fora da amostra (treino 2015–2022, teste 2023–2025)")

    resultados = {
        chave: analisar(dados.carregar_serie(geocode))
        for chave, (_, geocode) in RECORTES_E7.items()
    }

    for chave, r in resultados.items():
        etapa2.matriz_df(r["P_treino"]).to_csv(
            tab / f"e7_P_treino_{chave}.csv", float_format="%.6f"
        )

    df_prev = tabela_previsao(resultados)
    df_pi = tabela_pi_treino(resultados)
    df_2024 = tabela_serie_2024(resultados)

    df_prev.to_csv(tab / "e7_previsao.csv", index=False, float_format="%.6f")
    df_pi.to_csv(tab / "e7_pi_treino.csv", index=False, float_format="%.6f")
    df_2024.to_csv(tab / "e7_serie_2024_h4.csv", index=False, float_format="%.6f")
    figura_previsao_2024(resultados, fig / "e7_previsao_2024_h4.png")

    for chave, r in resultados.items():
        nome = RECORTES_E7[chave][0]
        print(f"  {nome} (π_treino = {np.round(r['pi_treino'], 4)}):")
        for _, row in r["avaliacoes"].iterrows():
            print(
                f"    h={int(row['horizonte'])} | {row['metodo']:12s} | "
                f"T={int(row['n_pares']):3d} | Brier={row['brier']:.4f} | "
                f"Log={row['log_score']:.4f}"
            )

    verificacoes = montar_verificacoes(resultados)
    verificacoes.to_csv(tab / "e7_verificacoes.csv", index=False)
    for _, v in verificacoes.iterrows():
        print(f"  [{'OK' if v['ok'] else 'FALHOU'}] {v['verificacao']} – {v['detalhe']}")
    if not verificacoes["ok"].all():
        raise RuntimeError(
            "Verificações obrigatórias da Etapa 7 falharam:\n"
            + "\n".join(verificacoes.loc[~verificacoes["ok"], "verificacao"])
        )


if __name__ == "__main__":
    main()
# [/IA]
