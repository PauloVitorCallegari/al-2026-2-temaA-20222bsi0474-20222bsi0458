"""Etapa 8 – A dinâmica é a mesma em toda parte e em todo tempo?

(a) Sazonalidade (ES agregado): separa as transições pela semana de ORIGEM
    (A = SE 1–26; B = SE 27 em diante, incluindo a SE 53), estima P̂_A e P̂_B,
    testa a homogeneidade com G² (duas implementações), calcula a matriz anual
    A = P̂_A^26 P̂_B^26 por dois caminhos e compara sua distribuição
    estacionária com o pi do ES.
(b) Ordem (Serra): cadeia de 2ª ordem como cadeia de 16 estados (X_{t-1}, X_t),
    comparação com a 1ª ordem pelo BIC sobre a mesma amostra de triplas e
    marginal estacionária em X_t.
(c) Municípios: pi_4, |lambda_2| e m_14 para todos os municípios elegíveis e
    pi_4 contra a população do Censo 2022.

Arquivos gerados
----------------
results/tabelas/e8_C_A_es.csv, e8_C_B_es.csv   contagens por semestre (ES)
results/tabelas/e8_P_A_es.csv, e8_P_B_es.csv   P̂_A e P̂_B
results/tabelas/e8_A_anual_es.csv              A = P̂_A^26 P̂_B^26
results/tabelas/e8_G2.csv                      teste G² de homogeneidade
results/tabelas/e8_gl_linhas.csv               c_i por linha (graus de liberdade)
results/tabelas/e8_pi_anual.csv                pi de A (2 métodos) x pi do ES
results/tabelas/e8_ordem_bic.csv               l, k, n e BIC das ordens 1 e 2 (Serra)
results/tabelas/e8_pares_nao_observados.csv    pares (i, j) sem triplas em Serra
results/tabelas/e8_pi16_serra.csv              pi de 16 estados, marginal x pi de 1ª ordem
results/tabelas/e8_municipios.csv              pi_4, |lambda_2| e m_14 dos elegíveis
results/tabelas/e8_top10_pi4.csv               10 maiores pi_4
results/tabelas/e8_verificacoes.csv            verificações obrigatórias da etapa
results/figuras/e8_pi4_populacao.png           pi_4 x população (escala log)

Requer results/e1_auditoria.csv (Etapa 1).

Uso:  python -m src.etapa8      (ou  python src/etapa8.py)
"""

# [IA] Claude Opus 5.5 (Claude Code) – 08/12/2026 – Etapa 8: sazonalidade (G², matriz anual), 2ª ordem com BIC e comparação entre municípios
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # permite rodar como "python src/etapa8.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import dados
from src import etapa2
from src import markov as mk

SE_FIM_A = 26          # transições com origem nas SE 1..26 formam o período A
SEMANAS_SEMESTRE = 26  # A = P_A^26 P_B^26
TOL_ESTOCASTICA = 1e-12
TOL_POTENCIA = 1e-12
TOL_PI = 1e-10
TOL_M = 1e-10
TOL_G2 = 1e-8
M = len(dados.NIVEIS)
K_CONSERVADOR = {1: M * (M - 1), 2: M * M * (M - 1)}   # 12 e 48


# ---------------------------------------------------------------------------
# Auxiliares de saída
# ---------------------------------------------------------------------------

def cientifico(df: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    """Converte colunas de discrepâncias para texto em notação %.6e."""
    df = df.copy()
    for c in colunas:
        df[c] = [f"{v:.6e}" for v in df[c]]
    return df


def rotulo_par(r: int) -> str:
    """Índice 0..15 do estado ampliado -> texto "(i,j)"."""
    return f"({r // M + 1},{r % M + 1})"


# ---------------------------------------------------------------------------
# (a) Sazonalidade
# ---------------------------------------------------------------------------

def separar_por_semestre(se, niveis, se_fim_a: int = SE_FIM_A) -> tuple[np.ndarray, np.ndarray]:
    """Contagens C_A e C_B de um município, separadas pela semana de ORIGEM.

    Mesma regra de transição válida de mk.contar_transicoes (semanas
    consecutivas, ambas com nível); a transição X_t -> X_{t+1} vai para A se a
    semana t é a SE 1..se_fim_a do seu ano e para B caso contrário (a SE 53
    entra em B). Portanto C_A + C_B = mk.contar_transicoes(se, niveis).
    """
    se = np.asarray(se, dtype=int)
    niveis = np.asarray(niveis, dtype=float)
    idx = np.array([mk.indice_semana(s) for s in se], dtype=int)
    if len(np.unique(idx)) != len(idx):
        raise ValueError("há semanas epidemiológicas duplicadas")
    ordem = np.argsort(idx)
    se, idx, niveis = se[ordem], idx[ordem], niveis[ordem]

    C_A = np.zeros((M, M), dtype=int)
    C_B = np.zeros((M, M), dtype=int)
    for t in range(len(idx) - 1):
        if idx[t + 1] - idx[t] != 1 or np.isnan(niveis[t]) or np.isnan(niveis[t + 1]):
            continue
        destino = C_A if se[t] % 100 <= se_fim_a else C_B
        destino[int(niveis[t]) - 1, int(niveis[t + 1]) - 1] += 1
    return C_A, C_B


def matriz_anual(P_A, P_B, n: int = SEMANAS_SEMESTRE) -> tuple[np.ndarray, np.ndarray]:
    """A = P_A^n P_B^n por quadrados sucessivos e por numpy.linalg.matrix_power."""
    A_quadrados = mk.potencia_quadrados(P_A, n) @ mk.potencia_quadrados(P_B, n)
    A_numpy = np.linalg.matrix_power(P_A, n) @ np.linalg.matrix_power(P_B, n)
    return A_quadrados, A_numpy


def analisar_sazonalidade(C_A, C_B, C_total) -> dict:
    """P̂_A, P̂_B, teste G², matriz anual e sua distribuição estacionária."""
    C_A, C_B = np.asarray(C_A), np.asarray(C_B)
    P_A, P_B = mk.estimar_P(C_A), mk.estimar_P(C_B)
    teste = mk.estatistica_G2(C_A, C_B)
    A, A_numpy = matriz_anual(P_A, P_B)
    pi_es = mk.pi_sistema_linear(mk.estimar_P(C_total))
    pi_A = mk.pi_sistema_linear(A)
    return {
        "C_A": C_A, "C_B": C_B, "C_total": np.asarray(C_total),
        "P_A": P_A, "P_B": P_B,
        **teste,
        "G2_contingencia": mk.estatistica_G2_contingencia(C_A, C_B),
        "c": ((C_A + C_B) > 0).sum(axis=1),
        "A": A, "A_numpy": A_numpy,
        "pi_A": pi_A, "pi_A_autovetor": mk.pi_autovetor(A),
        "pi_es": pi_es,
        "dist_pi": float(np.abs(pi_A - pi_es).sum()),
    }


def tabela_G2(s: dict) -> pd.DataFrame:
    rejeita = s["G2"] > s["quantil_95"]
    conclusao = ("G² > quantil 0,95: rejeita a homogeneidade entre A e B (5%)" if rejeita
                 else "G² <= quantil 0,95: não rejeita a homogeneidade entre A e B (5%)")
    df = pd.DataFrame([{
        "G2": s["G2"], "G2_contingencia": s["G2_contingencia"],
        "diferenca": abs(s["G2"] - s["G2_contingencia"]),
        "gl": s["gl"], "quantil_95": s["quantil_95"], "p_valor": s["p_valor"],
        "conclusao": conclusao,
    }])
    return cientifico(df, ["diferenca", "p_valor"])


def tabela_gl_linhas(s: dict) -> pd.DataFrame:
    C = s["C_A"] + s["C_B"]
    return pd.DataFrame({
        "nivel": list(dados.NIVEIS),
        "n_i_A": s["C_A"].sum(axis=1), "n_i_B": s["C_B"].sum(axis=1),
        "destinos_positivos_c_i": s["c"], "c_i_menos_1": np.maximum(s["c"] - 1, 0),
        "zeros_na_linha": [", ".join(f"{i + 1}->{j + 1}" for j in np.nonzero(C[i] == 0)[0])
                           for i in range(M)],
    })


def tabela_pi_anual(s: dict) -> pd.DataFrame:
    df = pd.DataFrame({
        "nivel": list(dados.NIVEIS),
        "pi_A_sistema": s["pi_A"], "pi_A_autovetor": s["pi_A_autovetor"],
        "pi_es": s["pi_es"], "pi_A_menos_pi_es": s["pi_A"] - s["pi_es"],
        "discrepancia_metodos": np.abs(s["pi_A"] - s["pi_A_autovetor"]),
        "dist_L1_pi_A_pi_es": s["dist_pi"],
    })
    return cientifico(df, ["discrepancia_metodos"])


# ---------------------------------------------------------------------------
# (b) Ordem da cadeia (Serra)
# ---------------------------------------------------------------------------

def analisar_ordem(se, niveis, pi_1a_ordem) -> dict:
    """Ordens 1 e 2 sobre a mesma amostra de triplas, BIC e marginal estacionária.

    pi_1a_ordem: distribuição estacionária da 1ª ordem estimada com todas as
    transições (Etapas 2 e 3), usada só na comparação com a marginal.
    """
    C2 = mk.contar_transicoes_2a_ordem(se, niveis)
    C1 = mk.colapsar_2a_ordem(C2)
    P1 = mk.estimar_P(C1)
    P2 = mk.estimar_P_2a_ordem(C2, P1)
    n = int(C2.sum())
    ll = {1: mk.log_verossimilhanca(C1, P1), 2: mk.log_verossimilhanca(C2, P2)}
    k = {1: mk.parametros_livres(C1), 2: mk.parametros_livres(C2)}
    pi16 = mk.pi_sistema_linear(P2)
    pi16_autovetor = mk.pi_autovetor(P2)
    marginal = mk.marginal_2a_ordem(pi16)
    return {
        "C2": C2, "C1": C1, "P1": P1, "P2": P2, "n": n, "ll": ll, "k": k,
        "bic": {o: mk.bic(ll[o], k[o], n) for o in (1, 2)},
        "bic_conservador": {o: mk.bic(ll[o], K_CONSERVADOR[o], n) for o in (1, 2)},
        "nao_observados": [r for r in range(M * M) if C2[r].sum() == 0],
        "pi16": pi16, "pi16_autovetor": pi16_autovetor,
        "marginal": marginal, "marginal_autovetor": mk.marginal_2a_ordem(pi16_autovetor),
        "pi_1a_ordem": np.asarray(pi_1a_ordem, dtype=float),
        "dist_marginal": float(np.abs(marginal - pi_1a_ordem).sum()),
    }


def tabela_bic(o: dict) -> pd.DataFrame:
    linhas = []
    for contagem, ks, bics in (("efetiva sum(c_i - 1)", o["k"], o["bic"]),
                               ("conservadora m^r (m - 1)", K_CONSERVADOR, o["bic_conservador"])):
        for ordem in (1, 2):
            linhas.append({"contagem_k": contagem, "ordem": ordem, "log_verossimilhanca": o["ll"][ordem],
                           "k": ks[ordem], "n_triplas": o["n"], "BIC": bics[ordem]})
    return pd.DataFrame(linhas)


def tabela_pares_nao_observados(o: dict) -> pd.DataFrame:
    return pd.DataFrame({
        "i_X_t_menos_1": [r // M + 1 for r in o["nao_observados"]],
        "j_X_t": [r % M + 1 for r in o["nao_observados"]],
        "triplas_observadas": [int(o["C2"][r].sum()) for r in o["nao_observados"]],
        "linha_usada": [f"linha {r % M + 1} da 1ª ordem" for r in o["nao_observados"]],
    }, columns=["i_X_t_menos_1", "j_X_t", "triplas_observadas", "linha_usada"])


def tabela_pi16(o: dict) -> pd.DataFrame:
    estados = pd.DataFrame({
        "tipo": "pi16", "estado": [rotulo_par(r) for r in range(M * M)],
        "pi_sistema": o["pi16"], "pi_autovetor": o["pi16_autovetor"], "pi_1a_ordem": np.nan,
        "dist_L1_marginal_pi_1a_ordem": np.nan,
    })
    marginal = pd.DataFrame({
        "tipo": "marginal_X_t", "estado": [str(k) for k in dados.NIVEIS],
        "pi_sistema": o["marginal"], "pi_autovetor": o["marginal_autovetor"],
        "pi_1a_ordem": o["pi_1a_ordem"], "dist_L1_marginal_pi_1a_ordem": o["dist_marginal"],
    })
    return pd.concat([estados, marginal], ignore_index=True)


# ---------------------------------------------------------------------------
# (c) Municípios elegíveis
# ---------------------------------------------------------------------------

def analisar_municipio(C) -> dict:
    """pi_4 (sistema, conferido pelo autovetor), |lambda_2| e m_14 (sistemas, conferido por Z)."""
    P = mk.estimar_P(C)
    pi = mk.pi_sistema_linear(P)
    M_sis = mk.primeira_passagem_sistemas(P)
    M_Z = mk.primeira_passagem_Z(P, pi)
    return {
        "transicoes": int(np.asarray(C).sum()),
        "pi_4": float(pi[3]),
        "modulo_lambda2": mk.modulo_lambda2(P),
        "m_14": float(M_sis[0, 3]),
        "disc_pi": float(np.max(np.abs(pi - mk.pi_autovetor(P)))),
        "disc_m14": float(abs(M_sis[0, 3] - M_Z[0, 3])),
    }


def analisar_municipios(contagens: dict[int, np.ndarray], municipios: pd.DataFrame,
                        elegiveis: list[int]) -> pd.DataFrame:
    info = municipios.set_index("geocode")
    linhas = []
    for g in elegiveis:
        linhas.append({"geocode": int(g), "nome": info.loc[g, "nome"],
                       "populacao_2022": int(info.loc[g, "populacao_2022"]),
                       **analisar_municipio(contagens[g])})
    return pd.DataFrame(linhas)


def figura_pi4_populacao(tab: pd.DataFrame, caminho: Path) -> None:
    """pi_4 x população (eixo x em escala log), com Serra e Vitória destacados."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    outros = tab[~tab["geocode"].isin([dados.SERRA, dados.ESCOLHIDO])]
    ax.scatter(outros["populacao_2022"], outros["pi_4"], marker="o", s=30,
               facecolors="white", edgecolors="black", label="Demais elegíveis")
    destaques = ((dados.SERRA, "s", "Serra"), (dados.ESCOLHIDO, "^", "Vitória"))
    for g, marcador, nome in destaques:
        linha = tab[tab["geocode"] == g]
        if linha.empty:
            continue
        x, y = float(linha["populacao_2022"].iloc[0]), float(linha["pi_4"].iloc[0])
        ax.scatter([x], [y], marker=marcador, s=90, color="black", label=nome, zorder=3)
        ax.annotate(nome, (x, y), xytext=(8, 6), textcoords="offset points", fontsize=10)
    ax.set_xscale("log")
    ax.set_xlabel("População (Censo 2022, escala log)")
    ax.set_ylabel("π₄ (fração estacionária no nível 4)")
    ax.set_title(f"π₄ x população – {len(tab)} municípios elegíveis do ES")
    ax.grid(True, which="both", color="0.85", linewidth=0.6)
    ax.legend(frameon=True, loc="upper left")
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Verificações obrigatórias
# ---------------------------------------------------------------------------

def montar_verificacoes(s: dict, C_es_etapa2, o: dict, tab_mun: pd.DataFrame) -> pd.DataFrame:
    itens = []
    soma = s["C_A"] + s["C_B"]
    itens.append(("C_A + C_B = matriz de contagens do ES da Etapa 2 (igualdade exata)",
                  bool(np.array_equal(soma, np.asarray(C_es_etapa2))),
                  f"soma de C_A + C_B = {int(soma.sum())}; Etapa 2 = {int(np.asarray(C_es_etapa2).sum())}"))

    dif = abs(s["G2"] - s["G2_contingencia"])
    itens.append((f"G² pelas duas implementações (tol. {TOL_G2:g})", dif <= TOL_G2,
                  f"|diferença| = {dif:.6e}"))

    for nome, P in (("P̂_A", s["P_A"]), ("P̂_B", s["P_B"]), ("A = P̂_A^26 P̂_B^26", s["A"])):
        desvio = float(np.max(np.abs(P.sum(axis=1) - 1)))
        itens.append((f"{nome} estocástica (tol. {TOL_ESTOCASTICA:g})",
                      mk.eh_estocastica(P, tol=TOL_ESTOCASTICA),
                      f"mínimo {P.min():.6e}; max |soma da linha - 1| = {desvio:.6e}"))

    dif = float(np.max(np.abs(s["A"] - s["A_numpy"])))
    itens.append((f"A por quadrados sucessivos x numpy.matrix_power (tol. {TOL_POTENCIA:g})",
                  dif <= TOL_POTENCIA, f"max |diferença| = {dif:.6e}"))

    dif = float(np.max(np.abs(s["pi_A"] - s["pi_A_autovetor"])))
    itens.append((f"pi de A: sistema linear x autovetor (tol. {TOL_PI:g})", dif <= TOL_PI,
                  f"max |diferença| = {dif:.6e}"))

    desvio = float(np.max(np.abs(o["P2"].sum(axis=1) - 1)))
    itens.append((f"Serra: cada linha de P̂2 (16 x 16) estocástica (tol. {TOL_ESTOCASTICA:g})",
                  mk.eh_estocastica(o["P2"], tol=TOL_ESTOCASTICA),
                  f"max |soma da linha - 1| = {desvio:.6e}"))
    itens.append(("Serra: P̂2 respeita a estrutura (i, j) -> (j, k)",
                  mk.respeita_estrutura_2a_ordem(o["P2"]),
                  f"{len(o['nao_observados'])} pares sem triplas usam a linha j da 1ª ordem"))

    s1, s2 = int(o["C1"].sum()), int(o["C2"].sum())
    itens.append(("Serra: soma de C1 colapsada = soma de C2 = n", s1 == s2 == o["n"],
                  f"soma C1 = {s1}; soma C2 = {s2}; n = {o['n']}"))

    dif = float(np.max(np.abs(o["pi16"] - o["pi16_autovetor"])))
    itens.append((f"Serra: pi de 16 estados, sistema linear x autovetor (tol. {TOL_PI:g})",
                  dif <= TOL_PI, f"max |diferença| = {dif:.6e}"))

    d_pi, d_m = float(tab_mun["disc_pi"].max()), float(tab_mun["disc_m14"].max())
    itens.append((f"{len(tab_mun)} municípios elegíveis: pi por sistema x autovetor (tol. {TOL_PI:g})",
                  d_pi <= TOL_PI, f"máximo entre os municípios = {d_pi:.6e}"))
    itens.append((f"{len(tab_mun)} municípios elegíveis: m_14 por sistemas x Z (tol. {TOL_M:g})",
                  d_m <= TOL_M, f"máximo entre os municípios = {d_m:.6e}"))
    return pd.DataFrame(itens, columns=["verificacao", "ok", "detalhe"])


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------

def main() -> None:
    dados.garantir_pastas()
    tab, fig = dados.DIR_TABELAS, dados.DIR_FIGURAS
    print("Etapa 8 – sazonalidade, ordem da cadeia e comparação entre municípios")

    auditoria = etapa2.ler_auditoria()
    municipios = dados.ler_municipios()
    series = {int(g): dados.carregar_serie(g) for g in municipios["geocode"]}

    # (a) sazonalidade, município a município e depois somado
    contagens = {g: mk.contar_transicoes(sr["SE"], sr["nivel"]) for g, sr in series.items()}
    C_es_etapa2 = etapa2.agregar(contagens)
    C_A = np.zeros((M, M), dtype=int)
    C_B = np.zeros((M, M), dtype=int)
    for sr in series.values():
        a, b = separar_por_semestre(sr["SE"], sr["nivel"])
        C_A += a
        C_B += b
    s = analisar_sazonalidade(C_A, C_B, C_es_etapa2)

    etapa2.matriz_df(s["C_A"]).to_csv(tab / "e8_C_A_es.csv")
    etapa2.matriz_df(s["C_B"]).to_csv(tab / "e8_C_B_es.csv")
    etapa2.matriz_df(s["P_A"]).to_csv(tab / "e8_P_A_es.csv", float_format="%.6f")
    etapa2.matriz_df(s["P_B"]).to_csv(tab / "e8_P_B_es.csv", float_format="%.6f")
    etapa2.matriz_df(s["A"]).to_csv(tab / "e8_A_anual_es.csv", float_format="%.6f")
    tabela_G2(s).to_csv(tab / "e8_G2.csv", index=False, float_format="%.6f")
    tabela_gl_linhas(s).to_csv(tab / "e8_gl_linhas.csv", index=False)
    tabela_pi_anual(s).to_csv(tab / "e8_pi_anual.csv", index=False, float_format="%.6f")

    # (b) ordem, Serra
    serra = series[dados.SERRA]
    pi_serra = mk.pi_sistema_linear(mk.estimar_P(contagens[dados.SERRA]))
    o = analisar_ordem(serra["SE"], serra["nivel"], pi_serra)
    tabela_bic(o).to_csv(tab / "e8_ordem_bic.csv", index=False, float_format="%.6f")
    tabela_pares_nao_observados(o).to_csv(tab / "e8_pares_nao_observados.csv", index=False)
    tabela_pi16(o).to_csv(tab / "e8_pi16_serra.csv", index=False, float_format="%.6f")

    # (c) municípios elegíveis
    elegiveis = [int(g) for g in auditoria.index[auditoria["elegivel"].astype(bool)]]
    tab_mun = analisar_municipios(contagens, municipios, elegiveis)
    cols = ["geocode", "nome", "populacao_2022", "transicoes", "pi_4", "modulo_lambda2", "m_14"]
    tab_mun[cols].to_csv(tab / "e8_municipios.csv", index=False, float_format="%.6f")
    top10 = tab_mun.sort_values("pi_4", ascending=False).head(10)[cols].reset_index(drop=True)
    top10.insert(0, "posicao", range(1, len(top10) + 1))
    top10.to_csv(tab / "e8_top10_pi4.csv", index=False, float_format="%.6f")
    figura_pi4_populacao(tab_mun, fig / "e8_pi4_populacao.png")

    print(f"  (a) G² = {s['G2']:.4f} (2ª impl. {s['G2_contingencia']:.4f}); gl = {s['gl']}; "
          f"quantil 0,95 = {s['quantil_95']:.4f}; p-valor = {s['p_valor']:.3e}")
    print(f"      pi_A = {np.round(s['pi_A'], 4)}; pi_ES = {np.round(s['pi_es'], 4)}; "
          f"||pi_A - pi||_1 = {s['dist_pi']:.4f}")
    print(f"  (b) Serra, n = {o['n']} triplas: BIC1 = {o['bic'][1]:.2f} (k = {o['k'][1]}); "
          f"BIC2 = {o['bic'][2]:.2f} (k = {o['k'][2]})")
    print(f"      conservador: BIC1 = {o['bic_conservador'][1]:.2f} (k = 12); "
          f"BIC2 = {o['bic_conservador'][2]:.2f} (k = 48)")
    print(f"      ||marginal - pi^(1)||_1 = {o['dist_marginal']:.4f}; "
          f"pares sem triplas: {[rotulo_par(r) for r in o['nao_observados']]}")
    print(f"  (c) {len(tab_mun)} municípios elegíveis; top 10 de pi_4:")
    for _, r in top10.iterrows():
        print(f"      {r['posicao']:2d}. {r['nome']:<24} pi_4 = {r['pi_4']:.4f}  "
              f"transições = {r['transicoes']}")

    verificacoes = montar_verificacoes(s, C_es_etapa2, o, tab_mun)
    verificacoes.to_csv(tab / "e8_verificacoes.csv", index=False)
    for _, v in verificacoes.iterrows():
        print(f"  [{'OK' if v['ok'] else 'FALHOU'}] {v['verificacao']} – {v['detalhe']}")
    if not verificacoes["ok"].all():
        raise RuntimeError("Verificações obrigatórias da Etapa 8 falharam:\n"
                           + "\n".join(verificacoes.loc[~verificacoes["ok"], "verificacao"]))


if __name__ == "__main__":
    main()
# [/IA]
