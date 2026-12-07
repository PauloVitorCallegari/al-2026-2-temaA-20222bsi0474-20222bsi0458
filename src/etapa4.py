"""Etapa 4 – Por quanto tempo o presente informa o futuro?

Para Serra, Vitória e ES agregado:

* espectro de P̂ (ordenado por módulo), |lambda_2| e meia-vida
  n_1/2 = ln(1/2) / ln|lambda_2|;
* diagonalização P̂ = V Lambda V^{-1}, número de condição
  kappa_1(V) = ||V||_1 ||V^{-1}||_1;
* P̂^52 por dois caminhos independentes: quadrados sucessivos (laço explícito
  em markov.potencia_quadrados) e V Lambda^52 V^{-1}, com ||diferença||_1;
* curvas ||e_i P̂^n - pi||_1 (i = 1..4) com a reta de referência C |lambda_2|^n.

Verificação obrigatória: soma dos autovalores = traço e produto = determinante
(tolerância 1e-10).

Arquivos gerados
----------------
results/tabelas/e4_espectro.csv              autovalores (parte real, imaginária, módulo)
results/tabelas/e4_resumo.csv                |lambda_2|, meia-vida, kappa_1(V), P^52 etc.
results/tabelas/e4_P52_<recorte>.csv         P̂^52 (quadrados sucessivos)
results/tabelas/e4_curvas_convergencia.csv   ||e_i P̂^n - pi||_1 e C|lambda_2|^n por n
results/tabelas/e4_verificacoes.csv          verificações da etapa
results/figuras/e4_convergencia.png          curvas em escala log (P&B)

Uso:  python -m src.etapa4      (ou  python src/etapa4.py)
"""

# [IA] Claude Opus 5.5 (Claude Code) – 07/12/2026 – Etapa 4: espectro, meia-vida, P^52 por dois métodos e convergência
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # permite rodar como "python src/etapa4.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import dados
from src import etapa2
from src import markov as mk

RECORTES = etapa2.RECORTES
N_POTENCIA = 52        # um ano de semanas epidemiológicas
N_MAX_CURVAS = 80      # horizonte das curvas de convergência
N_INICIO_ENVELOPE = 10  # a constante C é ajustada a partir deste passo
TOL_ESPECTRO = 1e-10
TOL_P52 = 1e-10


def norma1(M: np.ndarray) -> float:
    """Norma 1 induzida (máxima soma absoluta de coluna)."""
    return float(np.linalg.norm(np.asarray(M), 1))


# ---------------------------------------------------------------------------
# 1. Análise espectral de uma matriz
# ---------------------------------------------------------------------------

def constante_referencia(D: np.ndarray, lam2: float, n0: int = N_INICIO_ENVELOPE) -> float:
    """Menor C tal que C |lambda_2|^n >= ||e_i P^n - pi||_1 para todo i e n >= n0.

    A reta C|lambda_2|^n é, assim, um envelope das quatro curvas: se a
    convergência segue a taxa |lambda_2|, as curvas ficam paralelas à reta.
    """
    n = np.arange(D.shape[1])
    razoes = D[:, n0:] / lam2 ** n[n0:]
    return float(razoes.max())


def taxa_empirica(D: np.ndarray, n_ini: int = 30, n_fim: int = 60) -> float:
    """Taxa de decaimento observada: inclinação de ln max_i ||e_i P^n - pi||_1.

    Estimada por mínimos quadrados entre n_ini e n_fim; deve ficar próxima de
    |lambda_2| (Proposição 3 do enunciado).
    """
    n_fim = min(n_fim, D.shape[1] - 1)
    n_ini = min(n_ini, n_fim // 2)
    n = np.arange(n_ini, n_fim + 1)
    y = np.log(np.maximum(D[:, n_ini:n_fim + 1].max(axis=0), 1e-300))
    inclinacao = np.polyfit(n, y, 1)[0]
    return float(np.exp(inclinacao))


def analisar(P: np.ndarray, n: int = N_POTENCIA, n_max: int = N_MAX_CURVAS) -> dict:
    """Espectro, meia-vida, diagonalização, P^n por 2 métodos e curvas de convergência."""
    P = np.asarray(P, dtype=float)
    pi = mk.pi_sistema_linear(P)
    lam = mk.espectro(P)
    lam2 = float(np.abs(lam[1]))
    _, V, V_inv, kappa = mk.diagonalizar(P)

    Pn_quadrados = mk.potencia_quadrados(P, n)
    Pn_diagonal = mk.potencia_diagonal(P, n)

    D = mk.curvas_convergencia(P, pi, n_max)
    C = constante_referencia(D, lam2)

    return {
        "P": P,
        "pi": pi,
        "espectro": lam,
        "lambda2_mod": lam2,
        "lambda2_complexo": bool(abs(lam[1].imag) > 1e-12),
        "meia_vida": mk.meia_vida(P),
        "V": V,
        "V_inv": V_inv,
        "kappa1_V": kappa,
        "erro_traco": float(abs(lam.sum() - np.trace(P))),
        "erro_det": float(abs(np.prod(lam) - np.linalg.det(P))),
        "Pn_quadrados": Pn_quadrados,
        "Pn_diagonal": Pn_diagonal,
        "dif_Pn": norma1(Pn_quadrados - Pn_diagonal),
        "dist_Pn_pi": float(np.abs(Pn_quadrados - pi[None, :]).sum(axis=1).max()),
        "curvas": D,
        "C_ref": C,
        "taxa_empirica": taxa_empirica(D),
    }


# ---------------------------------------------------------------------------
# 2. Tabelas
# ---------------------------------------------------------------------------

def tabela_espectro(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        for k, lam in enumerate(r["espectro"], start=1):
            linhas.append({"recorte": chave, "k": k, "real": lam.real,
                           "imag": lam.imag, "modulo": abs(lam)})
    return pd.DataFrame(linhas)


def tabela_resumo(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        linhas.append({
            "recorte": chave,
            "lambda2_modulo": r["lambda2_mod"],
            "lambda2_complexo": r["lambda2_complexo"],
            "meia_vida_semanas": r["meia_vida"],
            "taxa_empirica_convergencia": r["taxa_empirica"],
            "kappa1_V": r["kappa1_V"],
            "norma1_P52_quadrados_menos_diagonal": r["dif_Pn"],
            "max_dist_eiP52_pi": r["dist_Pn_pi"],
            "erro_soma_autovalores_traco": r["erro_traco"],
            "erro_produto_autovalores_det": r["erro_det"],
            "C_referencia": r["C_ref"],
        })
    return pd.DataFrame(linhas)


def tabela_curvas(resultados: dict[str, dict]) -> pd.DataFrame:
    partes = []
    for chave, r in resultados.items():
        D = r["curvas"]
        n = np.arange(D.shape[1])
        df = pd.DataFrame({"recorte": chave, "n": n})
        for i in range(D.shape[0]):
            df[f"dist_e{i + 1}"] = D[i]
        df["referencia_C_lambda2_n"] = r["C_ref"] * r["lambda2_mod"] ** n
        partes.append(df)
    return pd.concat(partes, ignore_index=True)


# ---------------------------------------------------------------------------
# 3. Figura (legível em preto e branco)
# ---------------------------------------------------------------------------

ESTILOS = [("-", "o"), ("--", "s"), ("-.", "^"), (":", "D")]


def figura_convergencia(resultados: dict[str, dict], caminho: Path) -> None:
    fig, eixos = plt.subplots(1, len(resultados), figsize=(13, 4.3), sharey=True)
    for ax, (chave, r) in zip(eixos, resultados.items()):
        D = r["curvas"]
        n = np.arange(D.shape[1])
        for i, (linha, marcador) in enumerate(ESTILOS):
            ax.semilogy(n, np.maximum(D[i], 1e-16), linestyle=linha, marker=marcador,
                        markevery=8, markersize=4.5, color="black", linewidth=1,
                        markerfacecolor="white", label=f"$e_{i + 1}$ (nível {i + 1})")
        ax.semilogy(n, r["C_ref"] * r["lambda2_mod"] ** n, color="0.55", linewidth=2.2,
                    label=r"$C\,|\lambda_2|^n$")
        ax.set_title(f"{RECORTES[chave]}: |λ₂| = {r['lambda2_mod']:.4f}, "
                     f"n½ = {r['meia_vida']:.2f} sem.", fontsize=9.5)
        ax.set_xlabel("n (semanas)")
        ax.grid(True, which="both", color="0.88", linewidth=0.5)
    eixos[0].set_ylabel(r"$\|e_i \hat{P}^n - \pi\|_1$")
    eixos[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Verificações
# ---------------------------------------------------------------------------

def montar_verificacoes(resultados: dict[str, dict]) -> pd.DataFrame:
    itens = []
    for chave, r in resultados.items():
        nome = RECORTES[chave]
        itens.append((f"{nome}: soma dos autovalores = traço (tol. {TOL_ESPECTRO:g})",
                      r["erro_traco"] <= TOL_ESPECTRO, f"|Σλ - tr P̂| = {r['erro_traco']:.2e}", True))
        itens.append((f"{nome}: produto dos autovalores = determinante (tol. {TOL_ESPECTRO:g})",
                      r["erro_det"] <= TOL_ESPECTRO, f"|Πλ - det P̂| = {r['erro_det']:.2e}", True))
        itens.append((f"{nome}: P̂^{N_POTENCIA} por quadrados sucessivos = V Λ^{N_POTENCIA} V⁻¹ "
                      f"(tol. {TOL_P52:g})",
                      r["dif_Pn"] <= TOL_P52,
                      f"||diferença||_1 = {r['dif_Pn']:.2e}; κ₁(V) = {r['kappa1_V']:.2f}", True))
        itens.append((f"{nome}: P̂^{N_POTENCIA} estocástica (tol. {TOL_P52:g})",
                      mk.eh_estocastica(r["Pn_quadrados"], tol=TOL_P52), "", True))
        itens.append((f"{nome}: taxa observada de convergência ≈ |λ₂| (diferença < 0,01)",
                      abs(r["taxa_empirica"] - r["lambda2_mod"]) < 0.01,
                      f"taxa = {r['taxa_empirica']:.4f}; |λ₂| = {r['lambda2_mod']:.4f}", False))
    return pd.DataFrame(itens, columns=["verificacao", "ok", "detalhe", "obrigatoria"])


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------

def main() -> None:
    dados.garantir_pastas()
    tab, fig = dados.DIR_TABELAS, dados.DIR_FIGURAS
    print("Etapa 4 – espectro, meia-vida, P^52 e convergência")

    municipios = dados.ler_municipios()
    contagens = etapa2.contagens_todos(municipios)
    matrizes_C = {
        "serra": contagens[dados.SERRA],
        "vitoria": contagens[dados.ESCOLHIDO],
        "es": etapa2.agregar(contagens),
    }
    resultados = {chave: analisar(mk.estimar_P(C)) for chave, C in matrizes_C.items()}

    tabela_espectro(resultados).to_csv(tab / "e4_espectro.csv", index=False, float_format="%.6f")
    tabela_resumo(resultados).to_csv(tab / "e4_resumo.csv", index=False, float_format="%.6g")
    tabela_curvas(resultados).to_csv(tab / "e4_curvas_convergencia.csv", index=False, float_format="%.6e")
    for chave, r in resultados.items():
        etapa2.matriz_df(r["Pn_quadrados"]).to_csv(tab / f"e4_P52_{chave}.csv", float_format="%.6f")
    figura_convergencia(resultados, fig / "e4_convergencia.png")

    for chave, r in resultados.items():
        print(f"  {RECORTES[chave]}: λ = {np.round(r['espectro'], 4)}; |λ₂| = {r['lambda2_mod']:.4f}; "
              f"n½ = {r['meia_vida']:.2f} sem.; κ₁(V) = {r['kappa1_V']:.2f}; "
              f"||P52_q - P52_d||₁ = {r['dif_Pn']:.1e}; máx ||e_i P52 - π||₁ = {r['dist_Pn_pi']:.4f}")

    verificacoes = montar_verificacoes(resultados)
    verificacoes.to_csv(tab / "e4_verificacoes.csv", index=False)
    for _, v in verificacoes.iterrows():
        print(f"  [{'OK' if v['ok'] else 'FALHOU'}] {v['verificacao']} – {v['detalhe']}")
    falhas = verificacoes[verificacoes["obrigatoria"] & ~verificacoes["ok"]]
    if not falhas.empty:
        raise RuntimeError("Verificações obrigatórias da Etapa 4 falharam:\n"
                           + "\n".join(falhas["verificacao"]))


if __name__ == "__main__":
    main()
# [/IA]
