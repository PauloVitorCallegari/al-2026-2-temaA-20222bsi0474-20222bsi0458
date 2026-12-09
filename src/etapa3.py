"""Etapa 3 – Para onde a cadeia vai no longo prazo?

Calcula, para Serra, para o município escolhido (Vitória) e para o ES agregado:

* a distribuição estacionária pi por três métodos independentes:
  (i) sistema linear com normalização;
  (ii) método das potências explícito a partir de e_1, e_4 e uniforme (tol 10^-12);
  (iii) autovetor à esquerda de lambda = 1 via decomposição espectral de P̂^T;
* primitividade: menor k com P̂^k > 0 comparado ao limite de Wielandt (n-1)^2 + 1;
* comparação entre pi e a frequência empírica de ocupação de cada nível.

Arquivos gerados
----------------
results/tabelas/e3_pi_metodos.csv          pi por método, iterações, resíduo e concordância
results/tabelas/e3_iteracoes_potencias.csv iterações por ponto inicial e relação com |lambda_2|
results/tabelas/e3_primitividade.csv       menor k com P̂^k > 0, limite de Wielandt e min(P̂^k)
results/tabelas/e3_pi_vs_empirica.csv      pi versus frequência empírica por nível
results/tabelas/e3_verificacoes.csv        verificações obrigatórias da etapa
results/figuras/e3_pi_vs_empirica.png      comparação visual pi x frequência empírica (P&B)

Uso:  python -m src.etapa3      (ou  python src/etapa3.py)
"""

# [IA] Gemini 4 Neon (Antigravity) – 05/12/2026 (revisado 07/12/2026) – Etapa 3: distribuição estacionária (3 métodos), primitividade e frequência empírica
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # permite rodar como "python src/etapa3.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import dados
from src import etapa2
from src import markov as mk

TOL_POTENCIAS = 1e-12
TOL_CONCORDANCIA = 1e-10
TOL_SOMA = 1e-12
RECORTES = etapa2.RECORTES


# ---------------------------------------------------------------------------
# 1. Vetores iniciais e frequência empírica
# ---------------------------------------------------------------------------

def pontos_iniciais(n: int = mk.N_ESTADOS) -> dict[str, np.ndarray]:
    """Vetores iniciais exigidos pelo enunciado: e_1, e_4 e distribuição uniforme."""
    e1 = np.zeros(n, dtype=float)
    e1[0] = 1.0
    e4 = np.zeros(n, dtype=float)
    e4[-1] = 1.0
    uniforme = np.full(n, 1.0 / n, dtype=float)
    return {"e1": e1, "e4": e4, "uniforme": uniforme}


def frequencias_empiricas(municipios: pd.DataFrame) -> dict[str, np.ndarray]:
    """Frequência empírica de ocupação de cada nível para Serra, Vitória e ES agregado."""
    niveis_serra = dados.carregar_serie(dados.SERRA)["nivel"].to_numpy()
    niveis_escolhido = dados.carregar_serie(dados.ESCOLHIDO)["nivel"].to_numpy()
    niveis_es = np.concatenate([
        dados.carregar_serie(int(g))["nivel"].to_numpy()
        for g in municipios["geocode"]
    ])
    return {
        "serra": mk.frequencia_empirica(niveis_serra),
        "vitoria": mk.frequencia_empirica(niveis_escolhido),
        "es": mk.frequencia_empirica(niveis_es),
    }


# ---------------------------------------------------------------------------
# 2. Análise de um recorte (3 métodos, primitividade e comparação empírica)
# ---------------------------------------------------------------------------

def residuo_estacionaria(pi: np.ndarray, P: np.ndarray) -> float:
    """Resíduo ||pi P - pi||_1."""
    return float(np.abs(pi @ P - pi).sum())


def analisar(P: np.ndarray, freq_emp: np.ndarray, tol_pot: float = TOL_POTENCIAS) -> dict:
    """Executa todos os cálculos da Etapa 3 para uma matriz de transição P."""
    P = np.asarray(P, dtype=float)
    n = P.shape[0]

    # (i) Sistema linear com normalização
    pi_sis = mk.pi_sistema_linear(P)

    # (ii) Método das potências explícito a partir de e_1, e_4 e uniforme
    potencias = {}
    for nome_ini, pi0 in pontos_iniciais(n).items():
        pi_p, n_iter = mk.pi_potencias(P, pi0=pi0, tol=tol_pot)
        potencias[nome_ini] = {"pi": pi_p, "iteracoes": n_iter}

    # (iii) Autovetor à esquerda de lambda = 1
    pi_eig = mk.pi_autovetor(P)

    # Mapa unificado de todos os métodos para checar resíduos e concordância
    metodos = {
        "sistema_linear": {"pi": pi_sis, "iteracoes": None},
        "potencias_e1": potencias["e1"],
        "potencias_e4": potencias["e4"],
        "potencias_uniforme": potencias["uniforme"],
        "autovetor": {"pi": pi_eig, "iteracoes": None},
    }
    for info in metodos.values():
        info["residuo_L1"] = residuo_estacionaria(info["pi"], P)
        info["diff_L1_sistema"] = float(np.abs(info["pi"] - pi_sis).sum())

    # Máxima discrepância L1 entre todos os pares de métodos
    vetores = [info["pi"] for info in metodos.values()]
    max_diff_metodos = max(
        float(np.abs(a - b).sum())
        for i, a in enumerate(vetores)
        for b in vetores[i + 1:]
    )
    max_residuo = max(info["residuo_L1"] for info in metodos.values())

    # Primitividade e limite de Wielandt
    k_prim = mk.menor_k_primitiva(P)
    wielandt = mk.limite_wielandt(n)
    min_entrada_Pk = float(mk.potencia_quadrados(P, k_prim).min()) if k_prim is not None else 0.0

    # |lambda_2| para relacionar com o número de iterações
    lambda2_mod = mk.modulo_lambda2(P)
    iter_teorica = float(np.log(tol_pot) / np.log(lambda2_mod)) if 0 < lambda2_mod < 1 else np.nan

    # Comparação entre pi e frequência empírica
    freq_emp = np.asarray(freq_emp, dtype=float)
    dist_pi_empirica = float(np.abs(pi_sis - freq_emp).sum())

    return {
        "P": P,
        "pi": pi_sis,
        "metodos": metodos,
        "max_diff_metodos": max_diff_metodos,
        "max_residuo": max_residuo,
        "menor_k": k_prim,
        "limite_wielandt": wielandt,
        "min_entrada_Pk": min_entrada_Pk,
        "lambda2_mod": lambda2_mod,
        "iter_teorica": iter_teorica,
        "freq_empirica": freq_emp,
        "dist_pi_empirica": dist_pi_empirica,
    }


# ---------------------------------------------------------------------------
# 3. Tabelas e figura
# ---------------------------------------------------------------------------

def tabela_pi_metodos(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        for metodo, info in r["metodos"].items():
            linhas.append({
                "recorte": chave,
                "metodo": metodo,
                **{f"pi_{k}": v for k, v in zip(dados.NIVEIS, info["pi"])},
                "iteracoes": info["iteracoes"],
                "residuo_L1": info["residuo_L1"],
                "diff_L1_sistema": info["diff_L1_sistema"],
            })
    return pd.DataFrame(linhas)


def tabela_iteracoes(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        for ponto in ("e1", "e4", "uniforme"):
            info = r["metodos"][f"potencias_{ponto}"]
            linhas.append({
                "recorte": chave,
                "ponto_inicial": ponto,
                "iteracoes": info["iteracoes"],
                "lambda2_mod": r["lambda2_mod"],
                "estimativa_teorica": r["iter_teorica"],
                "residuo_L1": info["residuo_L1"],
            })
    return pd.DataFrame(linhas)


def tabela_primitividade(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        linhas.append({
            "recorte": chave,
            "primitiva": r["menor_k"] is not None,
            "menor_k": r["menor_k"],
            "limite_wielandt": r["limite_wielandt"],
            "min_entrada_Pk": r["min_entrada_Pk"],
        })
    return pd.DataFrame(linhas)


def tabela_pi_vs_empirica(resultados: dict[str, dict]) -> pd.DataFrame:
    linhas = []
    for chave, r in resultados.items():
        for idx, nivel in enumerate(dados.NIVEIS):
            pi_j = float(r["pi"][idx])
            emp_j = float(r["freq_empirica"][idx])
            linhas.append({
                "recorte": chave,
                "nivel": nivel,
                "pi": pi_j,
                "freq_empirica": emp_j,
                "diferenca_pi_menos_emp": pi_j - emp_j,
                "dist_L1_total": r["dist_pi_empirica"],
            })
    return pd.DataFrame(linhas)


def figura_pi_vs_empirica(resultados: dict[str, dict], caminho: Path) -> None:
    """Barras agrupadas em P&B comparando pi (estacionária) e frequência empírica."""
    fig, eixos = plt.subplots(1, len(resultados), figsize=(11.5, 3.8), sharey=True)
    x = np.arange(len(dados.NIVEIS))
    largura = 0.36

    for ax, (chave, r) in zip(eixos, resultados.items()):
        ax.bar(
            x - largura / 2, r["pi"], width=largura,
            color="0.25", edgecolor="black", label="Estacionária (π)",
        )
        ax.bar(
            x + largura / 2, r["freq_empirica"], width=largura,
            color="0.85", edgecolor="black", hatch="///", label="Frequência empírica",
        )
        ax.set_xticks(x, [f"{k}\n({dados.CORES[k]})" for k in dados.NIVEIS], fontsize=8)
        ax.set_title(f"{RECORTES[chave]} (‖π − f‖₁ = {r['dist_pi_empirica']:.4f})", fontsize=9.5)
        ax.grid(axis="y", color="0.85", linewidth=0.6)
        ax.set_axisbelow(True)

    ymax = max(
        max(float(r["pi"].max()), float(r["freq_empirica"].max()))
        for r in resultados.values()
    )
    eixos[0].set_ylabel("Proporção de semanas")
    eixos[0].set_ylim(0, min(1.0, ymax * 1.15))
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
        pi = r["pi"]
        itens.append((
            f"{nome}: concordância entre os 3 métodos até {TOL_CONCORDANCIA:g}",
            r["max_diff_metodos"] <= TOL_CONCORDANCIA,
            f"máx ||π_a - π_b||₁ = {r['max_diff_metodos']:.2e}",
        ))
        itens.append((
            f"{nome}: resíduo ||πP̂ - π||₁ registrado (<= {TOL_CONCORDANCIA:g})",
            r["max_residuo"] <= TOL_CONCORDANCIA,
            f"máx resíduo = {r['max_residuo']:.2e}",
        ))
        itens.append((
            f"{nome}: π > 0 e soma 1 (tol. {TOL_SOMA:g})",
            bool(np.all(pi > 0) and abs(pi.sum() - 1.0) <= TOL_SOMA),
            f"mín π = {pi.min():.6f}; |soma - 1| = {abs(pi.sum() - 1.0):.1e}",
        ))
        itens.append((
            f"{nome}: matriz primitiva com menor k <= limite de Wielandt ({r['limite_wielandt']})",
            bool(r["menor_k"] is not None and r["menor_k"] <= r["limite_wielandt"] and r["min_entrada_Pk"] > 0),
            f"k = {r['menor_k']}; mín entrada de P̂^k = {r['min_entrada_Pk']:.3e}",
        ))
        iters = [r["metodos"][f"potencias_{p}"]["iteracoes"] for p in ("e1", "e4", "uniforme")]
        est = r["iter_teorica"]
        iter_ok = bool(np.isfinite(est) and all(0.5 * est <= it <= 1.25 * est for it in iters))
        itens.append((
            f"{nome}: iterações do método das potências coerentes com |λ₂|",
            iter_ok,
            f"iter = {min(iters)}–{max(iters)}; estimativa ln(tol)/ln|λ₂| = {est:.1f} (|λ₂| = {r['lambda2_mod']:.4f})",
        ))
    return pd.DataFrame(itens, columns=["verificacao", "ok", "detalhe"])


def salvar_csv_formatado(df: pd.DataFrame, caminho: Path, formatos: dict[str, str]) -> None:
    """Salva DataFrame formatando colunas numéricas explicitamente para reprodutibilidade."""
    saida = df.copy()
    for col, fmt in formatos.items():
        if col not in saida.columns:
            continue
        if fmt == "int":
            saida[col] = saida[col].map(lambda v: "" if pd.isna(v) else str(int(v)))
        else:
            saida[col] = saida[col].map(lambda v: "" if pd.isna(v) else format(float(v), fmt))
    saida.to_csv(caminho, index=False)


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------

def main() -> None:
    dados.garantir_pastas()
    tab, fig = dados.DIR_TABELAS, dados.DIR_FIGURAS
    print("Etapa 3 – distribuição estacionária, primitividade e frequência empírica")

    municipios = dados.ler_municipios()
    contagens = etapa2.contagens_todos(municipios)
    matrizes_C = {
        "serra": contagens[dados.SERRA],
        "vitoria": contagens[dados.ESCOLHIDO],
        "es": etapa2.agregar(contagens),
    }
    freqs = frequencias_empiricas(municipios)
    resultados = {
        chave: analisar(mk.estimar_P(C), freqs[chave])
        for chave, C in matrizes_C.items()
    }

    salvar_csv_formatado(
        tabela_pi_metodos(resultados),
        tab / "e3_pi_metodos.csv",
        {
            "pi_1": ".6f", "pi_2": ".6f", "pi_3": ".6f", "pi_4": ".6f",
            "iteracoes": "int", "residuo_L1": ".3e", "diff_L1_sistema": ".3e",
        },
    )
    salvar_csv_formatado(
        tabela_iteracoes(resultados),
        tab / "e3_iteracoes_potencias.csv",
        {"iteracoes": "int", "lambda2_mod": ".6f", "estimativa_teorica": ".2f", "residuo_L1": ".3e"},
    )
    salvar_csv_formatado(
        tabela_primitividade(resultados),
        tab / "e3_primitividade.csv",
        {"menor_k": "int", "limite_wielandt": "int", "min_entrada_Pk": ".3e"},
    )
    tabela_pi_vs_empirica(resultados).to_csv(tab / "e3_pi_vs_empirica.csv", index=False, float_format="%.6f")
    figura_pi_vs_empirica(resultados, fig / "e3_pi_vs_empirica.png")

    for chave, r in resultados.items():
        iters = {p: r["metodos"][f"potencias_{p}"]["iteracoes"] for p in ("e1", "e4", "uniforme")}
        print(f"  {RECORTES[chave]}: π = {np.round(r['pi'], 4)}; f_emp = {np.round(r['freq_empirica'], 4)}; "
              f"||π - f||₁ = {r['dist_pi_empirica']:.4f}; k = {r['menor_k']} (Wielandt {r['limite_wielandt']}); "
              f"iter = {iters}; |λ₂| = {r['lambda2_mod']:.4f}")

    verificacoes = montar_verificacoes(resultados)
    verificacoes.to_csv(tab / "e3_verificacoes.csv", index=False)
    for _, v in verificacoes.iterrows():
        print(f"  [{'OK' if v['ok'] else 'FALHOU'}] {v['verificacao']} – {v['detalhe']}")
    if not verificacoes["ok"].all():
        raise RuntimeError("Verificações obrigatórias da Etapa 3 falharam:\n"
                           + "\n".join(verificacoes.loc[~verificacoes["ok"], "verificacao"]))


if __name__ == "__main__":
    main()
# [/IA]