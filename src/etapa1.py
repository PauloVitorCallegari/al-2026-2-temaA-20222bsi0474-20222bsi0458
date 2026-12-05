"""Etapa 1 – Os dados contam a história que pensamos?

Audita os dados congelados dos 78 municípios, confere os hashes do manifesto,
prepara a conferência com os Canais 2 e 3 e gera as figuras da etapa.

Arquivos gerados
----------------
results/e1_auditoria.csv                    auditoria por município (caminho do enunciado)
results/tabelas/e1_verificacoes.csv         verificações obrigatórias da etapa
results/tabelas/e1_hashes.csv               SHA-256 recalculado x manifesto
results/tabelas/e1_canal2_sorteio.csv       10 semanas sorteadas (semente 2026) por município
results/tabelas/e1_canal2_conferencia.csv   sorteio x nível visto no site (se preenchido)
results/tabelas/e1_canal3_serra_anual.csv   casos anuais de Serra (comparar com a Sesa)
results/tabelas/e1_frac_nivel3.csv          fração de semanas com nível >= 3 (município x ano)
results/figuras/e1_serie_serra.png          sequência de níveis de Serra no tempo
results/figuras/e1_mapa_calor_nivel3.png    mapa de calor município x ano (escala de cinza)

Uso:  python -m src.etapa1      (ou  python src/etapa1.py)
"""

# [IA] Claude Opus 5.5 (Antigravity) – 04/12/2026 – Etapa 1: auditoria, verificações, Canais 2 e 3 e figuras
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # permite rodar como "python src/etapa1.py"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import dados
from src import markov as mk

ARQ_AUDITORIA = dados.DIR_RESULTADOS / "e1_auditoria.csv"
ARQ_CANAL2_MANUAL = dados.DIR_DADOS / "conferencia" / "canal2_manual.csv"
N_SORTEIO = 10
COLS_NIVEL = [f"semanas_nivel_{k}" for k in dados.NIVEIS]


# ---------------------------------------------------------------------------
# 1. Auditoria de uma série
# ---------------------------------------------------------------------------

def contar_lacunas(se_ausentes) -> int:
    """Número de blocos maximais de semanas ausentes consecutivas."""
    if len(se_ausentes) == 0:
        return 0
    idx = np.sort([mk.indice_semana(s) for s in se_ausentes])
    return int(1 + np.sum(np.diff(idx) > 1))


def transicoes_por_datas(serie: pd.DataFrame) -> int:
    """Conta transições válidas por um caminho independente do calendário de markov.py.

    Usa a coluna ``data_iniSE`` fornecida pelo InfoDengue: um par de linhas é uma
    transição válida se as datas de início distam exatamente 7 dias e os dois
    níveis são válidos. Deve coincidir com ``markov.contar_transicoes``.
    """
    if len(serie) < 2:
        return 0
    ordenada = serie.assign(data=pd.to_datetime(serie["data_iniSE"])).sort_values("data")
    passo_dias = ordenada["data"].diff().dt.days
    niveis = ordenada["nivel"]
    validas = (passo_dias == 7) & niveis.notna() & niveis.shift(1).notna()
    return int(validas.sum())


def datas_inconsistentes(serie: pd.DataFrame) -> int:
    """Linhas cuja ``data_iniSE`` difere do domingo de início calculado para a SE."""
    esperadas = [str(mk.inicio_semana(se)) for se in serie["SE"]]
    observadas = serie["data_iniSE"].astype(str).str[:10]
    return int(np.sum(np.array(esperadas) != observadas.to_numpy()))


def auditar_serie(bruto: pd.DataFrame, calendario: list[int]) -> dict:
    """Auditoria de um CSV bruto: semanas, lacunas, duplicatas, transições, níveis e versões."""
    serie, n_duplicatas = dados.resolver_duplicatas(bruto)
    serie["nivel"] = dados.limpar_niveis(serie["nivel"])

    esperadas = set(calendario)
    no_periodo = serie["SE"].isin(esperadas)
    fora_periodo = int((~no_periodo).sum())
    serie = serie[no_periodo].reset_index(drop=True)

    ausentes = sorted(esperadas - set(serie["SE"]))
    niveis = serie["nivel"]
    por_nivel = {k: int((niveis == k).sum()) for k in dados.NIVEIS}
    n_transicoes = int(mk.contar_transicoes(serie["SE"], niveis).sum())
    versoes = serie["versao_modelo"].dropna().astype(str)

    return {
        "semanas_esperadas": len(calendario),
        "semanas_registradas": len(serie),
        "semanas_observadas": int(niveis.notna().sum()),
        "semanas_ausentes": len(ausentes),
        "lacunas": contar_lacunas(ausentes),
        "semanas_nivel_nulo": int(niveis.isna().sum()),
        "duplicatas": n_duplicatas,
        "registros_fora_periodo": fora_periodo,
        "transicoes_validas": n_transicoes,
        "transicoes_por_datas": transicoes_por_datas(serie),
        "datas_inconsistentes": datas_inconsistentes(serie),
        **{f"semanas_nivel_{k}": por_nivel[k] for k in dados.NIVEIS},
        "n_versoes_modelo": int(versoes.nunique()),
        "versao_modelo_min": versoes.min() if len(versoes) else "",
        "versao_modelo_max": versoes.max() if len(versoes) else "",
        "elegivel": dados.eh_elegivel(por_nivel, n_transicoes),
    }


def auditar_todos(municipios: pd.DataFrame, calendario: list[int]) -> pd.DataFrame:
    linhas = []
    for geocode, nome in zip(municipios["geocode"], municipios["nome"]):
        registro = auditar_serie(dados.ler_bruto(geocode), calendario)
        linhas.append({"geocode": int(geocode), "municipio": nome, **registro})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# 2. Integridade dos dados congelados
# ---------------------------------------------------------------------------

def verificar_manifesto() -> pd.DataFrame:
    """Recalcula o SHA-256 de cada arquivo do manifesto e compara."""
    manifesto = dados.ler_manifesto()
    linhas = []
    for arquivo, sha_manifesto in zip(manifesto["arquivo"], manifesto["sha256"]):
        caminho = dados.RAIZ / arquivo
        sha = dados.sha256_arquivo(caminho) if caminho.exists() else ""
        linhas.append({
            "arquivo": arquivo,
            "sha256_manifesto": sha_manifesto,
            "sha256_calculado": sha,
            "confere": sha == sha_manifesto,
        })
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# 3. Canais 2 e 3 (conferência)
# ---------------------------------------------------------------------------

def sortear_canal2(rng: np.random.Generator) -> pd.DataFrame:
    """Sorteia 10 semanas com nível registrado para Serra e, depois, para o escolhido.

    A ordem do sorteio (Serra primeiro, mesmo gerador) faz parte do protocolo:
    com default_rng(2026) o resultado é sempre o mesmo.
    """
    linhas = []
    for geocode in (dados.SERRA, dados.ESCOLHIDO):
        serie = dados.carregar_serie(geocode)
        serie = serie[serie["nivel"].notna()].reset_index(drop=True)
        escolhidas = np.sort(rng.choice(len(serie), size=N_SORTEIO, replace=False))
        for _, r in serie.iloc[escolhidas].iterrows():
            linhas.append({
                "geocode": geocode,
                "municipio": dados.nome_municipio(geocode),
                "SE": int(r["SE"]),
                "data_iniSE": r["data_iniSE"],
                "nivel_api": int(r["nivel"]),
                "cor_api": dados.CORES[int(r["nivel"])],
                "versao_modelo": r["versao_modelo"],
            })
    return pd.DataFrame(linhas)


def conferir_canal2(sorteio: pd.DataFrame) -> pd.DataFrame | None:
    """Cruza o sorteio com o nível visto no site do InfoDengue (preenchido à mão).

    Na primeira execução cria data/conferencia/canal2_manual.csv com a coluna
    ``nivel_site`` vazia. Depois de preenchida, gera a tabela de conferência.
    """
    if not ARQ_CANAL2_MANUAL.exists():
        ARQ_CANAL2_MANUAL.parent.mkdir(parents=True, exist_ok=True)
        modelo = sorteio[["geocode", "municipio", "SE", "data_iniSE"]].copy()
        modelo["nivel_site"] = ""
        modelo["observacao"] = ""
        modelo.to_csv(ARQ_CANAL2_MANUAL, index=False, encoding="utf-8")
        print(f"  Criado {ARQ_CANAL2_MANUAL.relative_to(dados.RAIZ)}: preencher a coluna "
              "nivel_site com o nível visto no site e rodar a etapa novamente.")
        return None

    manual = pd.read_csv(ARQ_CANAL2_MANUAL, dtype={"geocode": int, "SE": int})
    if manual["nivel_site"].isna().all():
        print(f"  {ARQ_CANAL2_MANUAL.relative_to(dados.RAIZ)} ainda sem nivel_site preenchido.")
        return None
    conferencia = sorteio.merge(manual[["geocode", "SE", "nivel_site", "observacao"]],
                                on=["geocode", "SE"], how="left")
    conferencia["confere"] = conferencia["nivel_api"] == conferencia["nivel_site"]
    return conferencia


def resumo_anual_serra() -> pd.DataFrame:
    """Total anual de casos de Serra na API, para comparar com o boletim da Sesa."""
    serie = dados.carregar_serie(dados.SERRA)
    serie["ano"] = serie["SE"] // 100
    return (serie.groupby("ano")
            .agg(semanas=("SE", "size"),
                 casos=("casos", "sum"),
                 casos_est=("casos_est", "sum"),
                 semanas_nivel_4=("nivel", lambda x: int((x == 4).sum())))
            .reset_index())


# ---------------------------------------------------------------------------
# 4. Fração de semanas com nível >= 3 e figuras
# ---------------------------------------------------------------------------

def fracao_nivel3(municipios: pd.DataFrame) -> pd.DataFrame:
    """Matriz município x ano com a fração das semanas observadas em nível >= 3."""
    anos = list(range(dados.ANO_INICIO, dados.ANO_FIM + 1))
    linhas = []
    for geocode, nome in zip(municipios["geocode"], municipios["nome"]):
        serie = dados.carregar_serie(geocode)
        serie = serie[serie["nivel"].notna()]
        fracao = (serie["nivel"] >= 3).groupby(serie["SE"] // 100).mean()
        linhas.append({"geocode": int(geocode), "municipio": nome,
                       **{str(a): fracao.get(a, np.nan) for a in anos}})
    return pd.DataFrame(linhas)


def figura_serie_serra(caminho: Path) -> None:
    serie = dados.carregar_serie(dados.SERRA)
    datas = pd.to_datetime(serie["data_iniSE"])
    anos = list(range(dados.ANO_INICIO, dados.ANO_FIM + 1))

    fig, ax = plt.subplots(figsize=(10, 3.2))
    for ano in range(dados.ANO_INICIO, dados.ANO_FIM + 1, 2):  # faixas alternadas por ano
        ax.axvspan(pd.Timestamp(ano, 1, 1), pd.Timestamp(ano + 1, 1, 1), color="0.92", zorder=0)
    ax.step(datas, serie["nivel"], where="post", color="black", linewidth=0.8)
    ax.set_yticks(list(dados.NIVEIS), [f"{k} – {dados.CORES[k]}" for k in dados.NIVEIS])
    ax.set_ylim(0.5, 4.5)
    ax.set_xlim(pd.Timestamp(dados.ANO_INICIO, 1, 1), datas.max())
    ax.set_xticks([pd.Timestamp(a, 1, 1) for a in anos], [str(a) for a in anos])
    ax.set_xlabel("Semana epidemiológica (data de início)")
    ax.set_ylabel("Nível de alerta")
    ax.grid(axis="y", color="0.8", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


def figura_mapa_calor(frac: pd.DataFrame, caminho: Path) -> None:
    anos = [c for c in frac.columns if c.isdigit()]
    valores = frac[anos].to_numpy(dtype=float)
    cmap = plt.get_cmap("Greys").copy()
    cmap.set_bad("white")

    fig, ax = plt.subplots(figsize=(7.5, 14))
    im = ax.imshow(valores, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(anos)), anos, rotation=45, fontsize=8)
    ax.set_yticks(range(len(frac)), frac["municipio"], fontsize=6)
    for rotulo, geocode in zip(ax.get_yticklabels(), frac["geocode"]):
        if geocode in (dados.SERRA, dados.ESCOLHIDO):
            rotulo.set_fontweight("bold")
            rotulo.set_fontsize(7)
    ax.set_xlabel("Ano")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Fração de semanas com nível ≥ 3")
    fig.tight_layout()
    fig.savefig(caminho, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Verificações obrigatórias
# ---------------------------------------------------------------------------

def montar_verificacoes(hashes: pd.DataFrame, auditoria: pd.DataFrame,
                        municipios: pd.DataFrame,
                        conferencia_canal2: pd.DataFrame | None = None) -> pd.DataFrame:
    esperados = {f"data/raw/{g}.csv" for g in municipios["geocode"]} | {"data/ibge_es_municipios.csv"}
    soma_niveis = auditoria[COLS_NIVEL].sum(axis=1)
    serra = auditoria.set_index("geocode").loc[dados.SERRA]
    escolhido = auditoria.set_index("geocode").loc[dados.ESCOLHIDO]

    if conferencia_canal2 is None:
        canal2_ok = False
        canal2_detalhe = "pendente: preencher nivel_site em data/conferencia/canal2_manual.csv"
    else:
        preenchidas = int(conferencia_canal2["nivel_site"].notna().sum())
        iguais = int(conferencia_canal2["confere"].sum())
        canal2_ok = preenchidas == len(conferencia_canal2)
        canal2_detalhe = (f"{preenchidas}/{len(conferencia_canal2)} preenchidas; "
                          f"{iguais}/{len(conferencia_canal2)} conferem com a API")

    itens = [
        ("Hash SHA-256 de cada arquivo igual ao do manifesto",
         bool(hashes["confere"].all()),
         f"{int(hashes['confere'].sum())}/{len(hashes)} arquivos conferem", True),
        ("Os 78 municípios e o CSV do IBGE constam no manifesto",
         esperados <= set(hashes["arquivo"]),
         f"{len(municipios)} municípios", True),
        ("Semanas registradas + ausentes = semanas esperadas",
         bool((auditoria["semanas_registradas"] + auditoria["semanas_ausentes"]
               == auditoria["semanas_esperadas"]).all()),
         f"{int(auditoria['semanas_esperadas'].iloc[0])} semanas esperadas por município", True),
        ("Soma das semanas por nível = semanas observadas",
         bool((soma_niveis == auditoria["semanas_observadas"]).all()),
         f"{int(soma_niveis.sum())} semanas observadas no total", True),
        ("Nenhuma transição atravessa lacuna (calendário de markov.py = passo de 7 dias em data_iniSE)",
         bool((auditoria["transicoes_validas"] == auditoria["transicoes_por_datas"]).all()),
         f"{int(auditoria['transicoes_validas'].sum())} transições válidas no ES", True),
        ("data_iniSE coerente com o calendário epidemiológico",
         bool((auditoria["datas_inconsistentes"] == 0).all()),
         f"{int(auditoria['datas_inconsistentes'].sum())} linhas inconsistentes", True),
        ("Conferência do Canal 2 (10 semanas por município no site do InfoDengue)",
         canal2_ok, canal2_detalhe, False),
        ("Serra elegível (>= 5 semanas por nível e >= 400 transições)",
         bool(serra["elegivel"]),
         f"níveis {[int(serra[c]) for c in COLS_NIVEL]}, {int(serra['transicoes_validas'])} transições", False),
        (f"{escolhido['municipio']} elegível (>= 5 semanas por nível e >= 400 transições)",
         bool(escolhido["elegivel"]),
         f"níveis {[int(escolhido[c]) for c in COLS_NIVEL]}, "
         f"{int(escolhido['transicoes_validas'])} transições", False),
    ]
    return pd.DataFrame(itens, columns=["verificacao", "ok", "detalhe", "obrigatoria"])


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------

def main() -> None:
    dados.garantir_pastas()
    calendario = dados.calendario_periodo()
    municipios = dados.ler_municipios()
    tab, fig = dados.DIR_TABELAS, dados.DIR_FIGURAS

    print("Etapa 1 – auditoria dos dados congelados")
    hashes = verificar_manifesto()
    hashes.to_csv(tab / "e1_hashes.csv", index=False)

    auditoria = auditar_todos(municipios, calendario)
    auditoria.to_csv(ARQ_AUDITORIA, index=False)

    rng = np.random.default_rng(dados.SEMENTE)
    sorteio = sortear_canal2(rng)
    sorteio.to_csv(tab / "e1_canal2_sorteio.csv", index=False)
    conferencia = conferir_canal2(sorteio)
    if conferencia is not None:
        conferencia.to_csv(tab / "e1_canal2_conferencia.csv", index=False)
        print(f"  Canal 2: {int(conferencia['confere'].sum())}/{len(conferencia)} semanas conferem")

    resumo_anual_serra().to_csv(tab / "e1_canal3_serra_anual.csv", index=False)

    frac = fracao_nivel3(municipios)
    frac.to_csv(tab / "e1_frac_nivel3.csv", index=False)
    figura_serie_serra(fig / "e1_serie_serra.png")
    figura_mapa_calor(frac, fig / "e1_mapa_calor_nivel3.png")

    verificacoes = montar_verificacoes(hashes, auditoria, municipios, conferencia)
    verificacoes.to_csv(tab / "e1_verificacoes.csv", index=False)
    for _, v in verificacoes.iterrows():
        print(f"  [{'OK' if v['ok'] else 'FALHOU'}] {v['verificacao']} – {v['detalhe']}")
    print(f"  Municípios elegíveis: {int(auditoria['elegivel'].sum())}/{len(auditoria)}")

    falhas = verificacoes[verificacoes["obrigatoria"] & ~verificacoes["ok"]]
    if not falhas.empty:
        raise RuntimeError("Verificações obrigatórias da Etapa 1 falharam:\n"
                           + "\n".join(falhas["verificacao"]))


if __name__ == "__main__":
    main()
# [/IA]