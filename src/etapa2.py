"""Etapa 2 – Como estimar a matriz e quanto confiar nela?

Calcula, para Serra, para o município escolhido (Vitória) e para o ES agregado
(soma das matrizes de contagens dos 78 municípios):

* a matriz de contagens C = (n_ij);
* o estimador de máxima verossimilhança P̂ (p_ij = n_ij / n_i) e seus
  erros-padrão sqrt(p_ij (1 - p_ij) / n_i);
* a versão suavizada por Laplace com alpha = 0,5 e o efeito sobre a
  distribuição estacionária, ||pi - pi^(alpha)||_1.

Arquivos gerados
----------------
results/tabelas/e2_C_<recorte>.csv           matriz de contagens
results/tabelas/e2_P_<recorte>.csv           P̂ (máxima verossimilhança)
results/tabelas/e2_EP_<recorte>.csv          erros-padrão de P̂
results/tabelas/e2_P_laplace_<recorte>.csv   P̂ suavizada (alpha = 0,5)
results/tabelas/e2_pi.csv                    pi com e sem suavização e ||pi - pi^(alpha)||_1
results/tabelas/e2_assimetria.csv            prob. de subir, permanecer e descer por nível
results/tabelas/e2_zeros.csv                 transições nunca observadas (n_ij = 0)
results/tabelas/e2_verificacoes.csv          verificações obrigatórias da etapa
results/figuras/e2_mapa_calor_P.png          mapas de calor de P̂ (escala de cinza)

<recorte> ∈ {serra, vitoria, es}.  Requer results/e1_auditoria.csv (Etapa 1).

Uso:  python -m src.etapa2      (ou  python src/etapa2.py)
"""

# [IA] Claude Opus 5.5 (Claude Code) – 04/12/2026 – Etapa 2: estimação de P, erros-padrão, Laplace e verificações
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # permite rodar como "python src/etapa2.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import dados
from src import markov as mk

ALPHA = 0.5
TOL = 1e-12
ARQ_AUDITORIA = dados.DIR_RESULTADOS / "e1_auditoria.csv"
RECORTES = {"serra": "Serra", "vitoria": "Vitória", "es": "ES agregado"}


# ---------------------------------------------------------------------------
# 1. Contagens
# ---------------------------------------------------------------------------

def contagens_municipio(geocode: int) -> np.ndarray:
    """Matriz C de um município, a partir da série tratada (regras da Etapa 1)."""
    serie = dados.carregar_serie(geocode)
    return mk.contar_transicoes(serie["SE"], serie["nivel"])


def contagens_todos(municipios: pd.DataFrame) -> dict[int, np.ndarray]:
    return {int(g): contagens_municipio(g) for g in municipios["geocode"]}


def agregar(contagens: dict[int, np.ndarray]) -> np.ndarray:
    """Matriz de contagens do ES: soma das matrizes dos municípios (Seção 5).

    Supõe que todos os municípios compartilham a mesma dinâmica (examinado na Etapa 8).
    """
    return np.sum(np.stack(list(contagens.values())), axis=0)


# ---------------------------------------------------------------------------
# 2. Estimação, incerteza e suavização
# ---------------------------------------------------------------------------

def analisar(C: np.ndarray, alpha: float = ALPHA) -> dict:
    """P̂ por máxima verossimilhança, erros-padrão, P̂ suavizada e efeito em pi."""
    P = mk.estimar_P(C)
    P_alpha = mk.estimar_P(C, alpha=alpha)
    pi = mk.pi_sistema_linear(P)
    pi_alpha = mk.pi_sistema_linear(P_alpha)
    return {
        "C": np.asarray(C),
        "P": P,
        "EP": mk.erro_padrao(P, C),
        "P_alpha": P_alpha,
        "pi": pi,
        "pi_alpha": pi_alpha,
        "dist_pi": float(np.abs(pi - pi_alpha).sum()),
    }


def assimetria(P: np.ndarray) -> pd.DataFrame:
    """Para cada nível i: Pr(subir), Pr(permanecer) e Pr(descer) na semana seguinte.

    subir = sum_{j>i} p_ij ; descer = sum_{j<i} p_ij ; salto2+ = Pr(|j - i| >= 2).
    """
    P = np.asarray(P, dtype=float)
    m = P.shape[0]
    linhas = []
    for i in range(m):
        linhas.append({
            "nivel": i + 1,
            "subir": P[i, i + 1:].sum(),
            "permanecer": P[i, i],
            "descer": P[i, :i].sum(),
            "salto_2_ou_mais": sum(P[i, j] for j in range(m) if abs(j - i) >= 2),
        })
    return pd.DataFrame(linhas)


def zeros(C: np.ndarray) -> list[tuple[int, int]]:
    """Pares (de, para), em níveis 1..4, com n_ij = 0."""
    return [(int(i) + 1, int(j) + 1) for i, j in zip(*np.nonzero(np.asarray(C) == 0))]


# ---------------------------------------------------------------------------
# 3. Saídas
# ---------------------------------------------------------------------------

def matriz_df(M: np.ndarray) -> pd.DataFrame:
    rotulos = list(dados.NIVEIS)
    return pd.DataFrame(M, index=[f"de_{k}" for k in rotulos], columns=[f"para_{k}" for k in rotulos])


def salvar_matrizes(chave: str, r: dict, pasta: Path) -> None:
    matriz_df(r["C"]).to_csv(pasta / f"e2_C_{chave}.csv")
    matriz_df(r["P"]).to_csv(pasta / f"e2_P_{chave}.csv", float_format="%.6f")
    matriz_df(r["EP"]).to_csv(pasta / f"e2_EP_{chave}.csv", float_format="%.6f")
    matriz_df(r["P_alpha"]).to_csv(pasta / f"e2_P_laplace_{chave}.csv", float_format="%.6f")


def tabela_pi(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        for metodo, pi in (("mle", r["pi"]), (f"laplace_{ALPHA}", r["pi_alpha"])):
            linhas.append({"recorte": chave, "metodo": metodo,
                           **{f"pi_{k}": v for k, v in zip(dados.NIVEIS, pi)},
                           "dist_L1_mle_laplace": r["dist_pi"]})
    return pd.DataFrame(linhas)


def figura_mapas(resultados: dict[str, dict], caminho: Path) -> None:
    """Três mapas de calor de P̂ em escala de cinza, com p_ij e o erro-padrão."""
    fig, eixos = plt.subplots(1, len(resultados), figsize=(13, 4.6))
    for ax, (chave, r) in zip(eixos, resultados.items()):
        P, EP = r["P"], r["EP"]
        im = ax.imshow(P, cmap="Greys", vmin=0, vmax=1)
        for i in range(P.shape[0]):
            for j in range(P.shape[1]):
                cor = "white" if P[i, j] > 0.5 else "black"
                ep = f"{EP[i, j]:.3f}" if EP[i, j] >= 5e-4 else f"{EP[i, j]:.0e}"
                texto = f"{P[i, j]:.3f}\n(±{ep})" if r["C"][i, j] > 0 else "0\n(n=0)"
                ax.text(j, i, texto, ha="center", va="center", fontsize=8, color=cor)
        ax.set_xticks(range(4), [str(k) for k in dados.NIVEIS])
        ax.set_yticks(range(4), [str(k) for k in dados.NIVEIS])
        ax.set_xlabel("Nível na semana t+1")
        ax.set_ylabel("Nível na semana t")
        ax.set_title(f"{RECORTES[chave]} ({int(r['C'].sum())} transições)", fontsize=10)
    cbar = fig.colorbar(im, ax=eixos, fraction=0.02, pad=0.02)
    cbar.set_label("Probabilidade de transição p̂ᵢⱼ")
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Verificações obrigatórias
# ---------------------------------------------------------------------------

def ler_auditoria() -> pd.DataFrame:
    if not ARQ_AUDITORIA.exists():
        raise FileNotFoundError(f"{ARQ_AUDITORIA.relative_to(dados.RAIZ)} não encontrado: "
                                "execute a Etapa 1 antes (python -m src.etapa1).")
    return pd.read_csv(ARQ_AUDITORIA).set_index("geocode")


def montar_verificacoes(resultados: dict[str, dict], contagens: dict[int, np.ndarray],
                        auditoria: pd.DataFrame) -> pd.DataFrame:
    itens = []
    for chave, r in resultados.items():
        for nome, P in (("P̂", r["P"]), (f"P̂ Laplace (α={ALPHA})", r["P_alpha"])):
            desvio = float(np.max(np.abs(P.sum(axis=1) - 1)))
            itens.append((f"{RECORTES[chave]}: {nome} ≥ 0 e P̂1 = 1 (tol. {TOL:g})",
                          mk.eh_estocastica(P, tol=TOL),
                          f"mínimo {P.min():.3g}; max |soma da linha - 1| = {desvio:.1e}"))

    esperado = {"serra": int(auditoria.loc[dados.SERRA, "transicoes_validas"]),
                "vitoria": int(auditoria.loc[dados.ESCOLHIDO, "transicoes_validas"]),
                "es": int(auditoria["transicoes_validas"].sum())}
    for chave, r in resultados.items():
        soma = int(r["C"].sum())
        itens.append((f"{RECORTES[chave]}: soma de C = transições válidas da Etapa 1",
                      soma == esperado[chave], f"soma de C = {soma}; Etapa 1 = {esperado[chave]}"))

    divergentes = [g for g, C in contagens.items()
                   if int(C.sum()) != int(auditoria.loc[g, "transicoes_validas"])]
    itens.append(("Cada um dos 78 municípios: soma de C = transições válidas da Etapa 1",
                  not divergentes,
                  f"{len(contagens) - len(divergentes)}/{len(contagens)} conferem"))
    return pd.DataFrame(itens, columns=["verificacao", "ok", "detalhe"])


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------

def main() -> None:
    dados.garantir_pastas()
    tab, fig = dados.DIR_TABELAS, dados.DIR_FIGURAS
    print("Etapa 2 – estimação de P̂, incerteza e suavização")

    auditoria = ler_auditoria()
    municipios = dados.ler_municipios()
    contagens = contagens_todos(municipios)
    matrizes_C = {"serra": contagens[dados.SERRA],
                  "vitoria": contagens[dados.ESCOLHIDO],
                  "es": agregar(contagens)}
    resultados = {chave: analisar(C) for chave, C in matrizes_C.items()}

    assim, zer = [], []
    for chave, r in resultados.items():
        salvar_matrizes(chave, r, tab)
        assim.append(assimetria(r["P"]).assign(recorte=chave))
        zer += [{"recorte": chave, "de": i, "para": j} for i, j in zeros(r["C"])]
    tabela_pi(resultados).to_csv(tab / "e2_pi.csv", index=False, float_format="%.6f")
    cols = ["recorte", "nivel", "subir", "permanecer", "descer", "salto_2_ou_mais"]
    pd.concat(assim)[cols].to_csv(tab / "e2_assimetria.csv", index=False, float_format="%.6f")
    pd.DataFrame(zer, columns=["recorte", "de", "para"]).to_csv(tab / "e2_zeros.csv", index=False)
    figura_mapas(resultados, fig / "e2_mapa_calor_P.png")

    for chave, r in resultados.items():
        print(f"  {RECORTES[chave]}: {int(r['C'].sum())} transições; "
              f"pi = {np.round(r['pi'], 4)}; ||pi - pi^(α)||_1 = {r['dist_pi']:.2e}; "
              f"zeros em C: {zeros(r['C'])}")

    verificacoes = montar_verificacoes(resultados, contagens, auditoria)
    verificacoes.to_csv(tab / "e2_verificacoes.csv", index=False)
    for _, v in verificacoes.iterrows():
        print(f"  [{'OK' if v['ok'] else 'FALHOU'}] {v['verificacao']} – {v['detalhe']}")
    if not verificacoes["ok"].all():
        raise RuntimeError("Verificações obrigatórias da Etapa 2 falharam:\n"
                           + "\n".join(verificacoes.loc[~verificacoes["ok"], "verificacao"]))


if __name__ == "__main__":
    main()
# [/IA]
