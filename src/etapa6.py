"""Etapa 6 – Quando o amarelo acende, o vermelho virá?

Para Serra, Vitória e ES agregado:

(a) nível 4 absorvente: N = (I - Q)^{-1}, t = N1 (semanas até o primeiro
    vermelho saindo de 1, 2, 3), Var = (2N - I)t - t∘t e desvio-padrão;
(b) transientes {2, 3} e absorventes {1, 4}: B = NR, probabilidade de chegar
    ao vermelho antes de voltar ao verde;
(c) verificação empírica de (b): episódios que começam na entrada no nível 2
    vindo do 1 e terminam na primeira visita a 1 ou a 4; proporção terminada
    em 4 com intervalo de Wilson de 95%;
(d) N pela inversa x soma parcial da série de Neumann sum_{k=0}^{K} Q^k.

Verificações: B1 = 1; t igual a m_i4 da primeira passagem (caminho
independente, Etapa 5); N pela inversa = N por Neumann; ||Q^m||_inf < 1 para
algum m (Proposição 4: garante a invertibilidade de I - Q).

Arquivos gerados
----------------
results/tabelas/e6_absorcao_nivel4.csv   t, Var e desvio-padrão por nível inicial (a)
results/tabelas/e6_N_<recorte>.csv       matriz fundamental N de (a)
results/tabelas/e6_B.csv                 probabilidades de absorção (b)
results/tabelas/e6_episodios.csv         episódios empíricos x B, com IC de 95% (c)
results/tabelas/e6_neumann.csv           erro ||S_K - N||_1 por K (d)
results/tabelas/e6_verificacoes.csv      verificações da etapa
results/figuras/e6_neumann.png           convergência da série de Neumann (P&B)
results/figuras/e6_B_vs_empirico.png     B teórico x proporção empírica com IC

Uso:  python -m src.etapa6      (ou  python src/etapa6.py)
"""

# [IA] Claude Opus 5.5 (Claude Code) – 07/12/2026 – Etapa 6: cadeia absorvente, Neumann e episódios empíricos
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # permite rodar como "python src/etapa6.py"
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
CENARIOS = {  # nome: (transientes, absorventes)
    "a_vermelho_absorvente": ([1, 2, 3], [4]),
    "b_verde_ou_vermelho": ([2, 3], [1, 4]),
}
TOL = 1e-10
TOL_B = 1e-12
K_MAX = 20_000


def norma1(M: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(M), 1))


# ---------------------------------------------------------------------------
# 1. Série de Neumann
# ---------------------------------------------------------------------------

def curva_neumann(Q: np.ndarray, N: np.ndarray, tol: float = TOL, k_max: int = K_MAX):
    """Erros ||S_K - N||_1 da soma parcial S_K = sum_{k=0}^{K} Q^k, K = 0, 1, ...

    Calculada de forma incremental (S_K = S_{K-1} + Q^K) até o erro ficar
    abaixo de ``tol``. Retorna (array de erros, primeiro K com erro < tol).
    """
    Q = np.asarray(Q, dtype=float)
    termo = np.eye(Q.shape[0])
    soma = termo.copy()
    erros = [norma1(soma - N)]
    while erros[-1] >= tol and len(erros) <= k_max:
        termo = termo @ Q
        soma = soma + termo
        erros.append(norma1(soma - N))
    if erros[-1] >= tol:
        raise RuntimeError("série de Neumann não atingiu a tolerância")
    return np.array(erros), len(erros) - 1


def menor_m_contracao(Q: np.ndarray, m_max: int = 1000) -> int | None:
    """Menor m com ||Q^m||_inf < 1 (hipótese da Proposição 4)."""
    Q = np.asarray(Q, dtype=float)
    Qm = np.eye(Q.shape[0])
    for m in range(1, m_max + 1):
        Qm = Qm @ Q
        if np.abs(Qm).sum(axis=1).max() < 1:
            return m
    return None


# ---------------------------------------------------------------------------
# 2. Análise de uma matriz
# ---------------------------------------------------------------------------

def analisar(P: np.ndarray) -> dict:
    P = np.asarray(P, dtype=float)
    r = {"P": P, "M": mk.primeira_passagem_sistemas(P)}
    for nome, (transientes, absorventes) in CENARIOS.items():
        a = mk.absorvente(P, transientes, absorventes)
        erros, k_conv = curva_neumann(a["Q"], a["N"])
        a.update({
            "transientes": transientes,
            "absorventes": absorventes,
            "erros_neumann": erros,
            "K_convergencia": k_conv,
            "erro_neumann_final": norma1(mk.neumann(a["Q"], k_conv) - a["N"]),
            "raio_espectral_Q": float(np.max(np.abs(np.linalg.eigvals(a["Q"])))),
            "m_contracao": menor_m_contracao(a["Q"]),
        })
        r[nome] = a
    return r


# ---------------------------------------------------------------------------
# 3. Episódios empíricos (c)
# ---------------------------------------------------------------------------

def episodios_municipios(geocodes) -> np.ndarray:
    """Níveis finais (1 ou 4) dos episódios 1→2 ... →{1, 4} somados nos municípios."""
    finais = []
    for g in geocodes:
        serie = dados.carregar_serie(g)
        finais.append(mk.episodios(serie["SE"], serie["nivel"], de=1, para=2, alvos=(1, 4)))
    return np.concatenate(finais) if finais else np.array([], dtype=int)


def resumir_episodios(finais: np.ndarray, B_2_4: float) -> dict:
    n = int(len(finais))
    k = int(np.sum(finais == 4))
    ic = mk.ic_wilson(k, n) if n > 0 else (np.nan, np.nan)
    return {
        "n_episodios": n,
        "n_terminam_em_4": k,
        "n_terminam_em_1": n - k,
        "proporcao_4": k / n if n else np.nan,
        "ic95_inf": ic[0],
        "ic95_sup": ic[1],
        "B_2_para_4": B_2_4,
        "B_dentro_do_ic": bool(ic[0] <= B_2_4 <= ic[1]) if n else False,
    }


# ---------------------------------------------------------------------------
# 4. Tabelas e figuras
# ---------------------------------------------------------------------------

def tabela_absorcao(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        a = r["a_vermelho_absorvente"]
        for idx, nivel in enumerate(a["transientes"]):
            linhas.append({"recorte": chave, "nivel_inicial": nivel,
                           "t_semanas": a["t"][idx], "var": a["var"][idx], "dp_semanas": a["dp"][idx],
                           "m_i4_primeira_passagem": r["M"][nivel - 1, 3]})
    return pd.DataFrame(linhas)


def tabela_B(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        b = r["b_verde_ou_vermelho"]
        for idx, nivel in enumerate(b["transientes"]):
            linhas.append({"recorte": chave, "nivel_inicial": nivel,
                           "prob_absorcao_em_1": b["B"][idx, 0], "prob_absorcao_em_4": b["B"][idx, 1],
                           "t_semanas_ate_1_ou_4": b["t"][idx]})
    return pd.DataFrame(linhas)


def tabela_neumann(resultados: dict[str, dict]) -> pd.DataFrame:
    partes = []
    for chave, r in resultados.items():
        for nome in CENARIOS:
            erros = r[nome]["erros_neumann"]
            partes.append(pd.DataFrame({"recorte": chave, "cenario": nome,
                                        "K": np.arange(len(erros)), "erro_norma1": erros}))
    return pd.concat(partes, ignore_index=True)


def figura_neumann(resultados: dict[str, dict], caminho: Path) -> None:
    estilos = {"serra": ("-", "o"), "vitoria": ("--", "s"), "es": (":", "^")}
    titulos = {"a_vermelho_absorvente": "(a) nível 4 absorvente — Q de 3×3",
               "b_verde_ou_vermelho": "(b) absorventes {1, 4} — Q de 2×2"}
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
    for ax, nome in zip(eixos, CENARIOS):
        for chave, r in resultados.items():
            erros = r[nome]["erros_neumann"]
            linha, marcador = estilos[chave]
            ax.semilogy(np.arange(len(erros)), np.maximum(erros, 1e-17), linestyle=linha,
                        marker=marcador, markevery=max(len(erros) // 10, 1), markersize=4.5,
                        markerfacecolor="white", color="black", linewidth=1,
                        label=f"{RECORTES[chave]} (ρ(Q) = {r[nome]['raio_espectral_Q']:.3f})")
        ax.axhline(TOL, color="0.55", linewidth=1.5, linestyle="-.", label="tolerância 10⁻¹⁰")
        ax.set_xlabel("K (termos da soma parcial)")
        ax.set_title(titulos[nome], fontsize=10)
        ax.grid(True, which="both", color="0.88", linewidth=0.5)
        ax.legend(fontsize=8)
    eixos[0].set_ylabel(r"$\|\sum_{k=0}^{K} Q^k - N\|_1$")
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


def figura_B_vs_empirico(episodios: pd.DataFrame, caminho: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    y = np.arange(len(episodios))
    erro = [episodios["proporcao_4"] - episodios["ic95_inf"],
            episodios["ic95_sup"] - episodios["proporcao_4"]]
    ax.errorbar(episodios["proporcao_4"], y, xerr=erro, fmt="o", color="black",
                markerfacecolor="white", capsize=4, label="proporção observada (IC 95% de Wilson)")
    ax.scatter(episodios["B_2_para_4"], y, marker="x", s=70, color="black", zorder=3,
               label="B (modelo): Pr(4 antes de 1 | 2)")
    ax.set_yticks(y, [f"{RECORTES[c]}\n(n = {n} episódios)"
                      for c, n in zip(episodios["recorte"], episodios["n_episodios"])])
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("Probabilidade de chegar ao vermelho antes de voltar ao verde")
    ax.grid(axis="x", color="0.88", linewidth=0.5)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Verificações
# ---------------------------------------------------------------------------

def montar_verificacoes(resultados: dict[str, dict], episodios: pd.DataFrame) -> pd.DataFrame:
    itens = []
    for chave, r in resultados.items():
        nome = RECORTES[chave]
        a, b = r["a_vermelho_absorvente"], r["b_verde_ou_vermelho"]
        desvio_B = float(np.max(np.abs(b["B"].sum(axis=1) - 1)))
        itens.append((f"{nome}: B1 = 1 (tol. {TOL_B:g})", desvio_B <= TOL_B,
                      f"max |soma da linha - 1| = {desvio_B:.1e}", True))
        dif_t = float(np.max(np.abs(a["t"] - r["M"][:3, 3])))
        itens.append((f"{nome}: t (4 absorvente) = m_i4 da primeira passagem (tol. {TOL:g})",
                      dif_t <= TOL, f"max |t - m_i4| = {dif_t:.1e}", True))
        for cen, x in (("a", a), ("b", b)):
            itens.append((f"{nome} ({cen}): N pela inversa = soma parcial de Neumann (tol. {TOL:g})",
                          x["erro_neumann_final"] < TOL,
                          f"K = {x['K_convergencia']}; erro = {x['erro_neumann_final']:.1e}", True))
            itens.append((f"{nome} ({cen}): ||Q^m||_inf < 1 para algum m (I - Q invertível)",
                          x["m_contracao"] is not None,
                          f"m = {x['m_contracao']}; ρ(Q) = {x['raio_espectral_Q']:.4f}", True))
        itens.append((f"{nome}: variâncias do tempo de absorção >= 0",
                      bool(np.all(a["var"] >= 0)), f"mín Var = {a['var'].min():.2f}", True))
    for _, e in episodios.iterrows():
        itens.append((f"{RECORTES[e['recorte']]}: B dentro do IC 95% da proporção empírica",
                      bool(e["B_dentro_do_ic"]),
                      f"B = {e['B_2_para_4']:.3f}; observado {e['n_terminam_em_4']}/{e['n_episodios']} = "
                      f"{e['proporcao_4']:.3f}; IC [{e['ic95_inf']:.3f}; {e['ic95_sup']:.3f}]", False))
    return pd.DataFrame(itens, columns=["verificacao", "ok", "detalhe", "obrigatoria"])


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------

def main() -> None:
    dados.garantir_pastas()
    tab, fig = dados.DIR_TABELAS, dados.DIR_FIGURAS
    print("Etapa 6 – cadeia absorvente, série de Neumann e episódios empíricos")

    municipios = dados.ler_municipios()
    contagens = etapa2.contagens_todos(municipios)
    matrizes_C = {
        "serra": contagens[dados.SERRA],
        "vitoria": contagens[dados.ESCOLHIDO],
        "es": etapa2.agregar(contagens),
    }
    geocodes = {"serra": [dados.SERRA], "vitoria": [dados.ESCOLHIDO],
                "es": list(municipios["geocode"])}
    resultados = {chave: analisar(mk.estimar_P(C)) for chave, C in matrizes_C.items()}

    episodios = pd.DataFrame([
        {"recorte": chave,
         **resumir_episodios(episodios_municipios(geocodes[chave]),
                             resultados[chave]["b_verde_ou_vermelho"]["B"][0, 1])}
        for chave in resultados
    ])

    tabela_absorcao(resultados).to_csv(tab / "e6_absorcao_nivel4.csv", index=False, float_format="%.6f")
    tabela_B(resultados).to_csv(tab / "e6_B.csv", index=False, float_format="%.6f")
    episodios.to_csv(tab / "e6_episodios.csv", index=False, float_format="%.6f")
    tabela_neumann(resultados).to_csv(tab / "e6_neumann.csv", index=False, float_format="%.6e")
    for chave, r in resultados.items():
        N = r["a_vermelho_absorvente"]["N"]
        rotulos = [str(k) for k in CENARIOS["a_vermelho_absorvente"][0]]
        pd.DataFrame(N, index=[f"de_{k}" for k in rotulos],
                     columns=[f"visitas_{k}" for k in rotulos]).to_csv(tab / f"e6_N_{chave}.csv",
                                                                       float_format="%.6f")
    figura_neumann(resultados, fig / "e6_neumann.png")
    figura_B_vs_empirico(episodios, fig / "e6_B_vs_empirico.png")

    for chave, r in resultados.items():
        a, b = r["a_vermelho_absorvente"], r["b_verde_ou_vermelho"]
        e = episodios.set_index("recorte").loc[chave]
        print(f"  {RECORTES[chave]}: t = {np.round(a['t'], 1)} sem. (dp {np.round(a['dp'], 1)}); "
              f"B(2→4) = {b['B'][0, 1]:.3f}, B(3→4) = {b['B'][1, 1]:.3f}; "
              f"empírico {int(e['n_terminam_em_4'])}/{int(e['n_episodios'])} = {e['proporcao_4']:.3f} "
              f"[{e['ic95_inf']:.3f}; {e['ic95_sup']:.3f}]")

    verificacoes = montar_verificacoes(resultados, episodios)
    verificacoes.to_csv(tab / "e6_verificacoes.csv", index=False)
    for _, v in verificacoes.iterrows():
        print(f"  [{'OK' if v['ok'] else 'FALHOU'}] {v['verificacao']} – {v['detalhe']}")
    falhas = verificacoes[verificacoes["obrigatoria"] & ~verificacoes["ok"]]
    if not falhas.empty:
        raise RuntimeError("Verificações obrigatórias da Etapa 6 falharam:\n"
                           + "\n".join(falhas["verificacao"]))


if __name__ == "__main__":
    main()
# [/IA]
