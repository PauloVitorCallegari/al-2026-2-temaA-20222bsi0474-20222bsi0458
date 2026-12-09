"""Acesso aos dados congelados (data/) e convenções comuns a todas as etapas.

Nenhuma função deste módulo acessa a internet: tudo é lido da cópia congelada
registrada em data/MANIFEST.txt. As etapas 1 a 8 importam daqui os caminhos,
os municípios analisados e a série tratada de cada município.
"""

# [IA] Claude Opus 5.5 (Antigravity) – 04/12/2026 – leitura dos dados congelados e regras de tratamento
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src import markov as mk

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------

RAIZ = Path(__file__).resolve().parents[1]
DIR_DADOS = RAIZ / "data"
DIR_RAW = DIR_DADOS / "raw"
ARQ_MANIFESTO = DIR_DADOS / "MANIFEST.txt"
ARQ_IBGE = DIR_DADOS / "ibge_es_municipios.csv"
DIR_RESULTADOS = RAIZ / "results"
DIR_TABELAS = DIR_RESULTADOS / "tabelas"
DIR_FIGURAS = DIR_RESULTADOS / "figuras"

# ---------------------------------------------------------------------------
# Parâmetros do trabalho
# ---------------------------------------------------------------------------

SERRA = 3205002
ESCOLHIDO = 3205309  # Vitória
ANO_INICIO, ANO_FIM = 2015, 2025
SEMENTE = 2026
NIVEIS = (1, 2, 3, 4)
CORES = {1: "verde", 2: "amarelo", 3: "laranja", 4: "vermelho"}
MIN_SEMANAS_POR_NIVEL = 5
MIN_TRANSICOES = 400


def garantir_pastas() -> None:
    """Cria results/tabelas e results/figuras, se ainda não existirem."""
    DIR_TABELAS.mkdir(parents=True, exist_ok=True)
    DIR_FIGURAS.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Municípios, manifesto e arquivos brutos
# ---------------------------------------------------------------------------

def ler_municipios() -> pd.DataFrame:
    """Os 78 municípios do ES (geocode, nome, populacao_2022), ordenados por geocode."""
    df = pd.read_csv(ARQ_IBGE, dtype={"geocode": int})
    return df.sort_values("geocode").reset_index(drop=True)


def nome_municipio(geocode: int) -> str:
    municipios = ler_municipios()
    return str(municipios.loc[municipios["geocode"] == int(geocode), "nome"].iloc[0])


def caminho_bruto(geocode: int) -> Path:
    return DIR_RAW / f"{int(geocode)}.csv"


def ler_bruto(geocode: int) -> pd.DataFrame:
    """CSV bruto do InfoDengue, exatamente como foi congelado."""
    return pd.read_csv(caminho_bruto(geocode))


def ler_manifesto() -> pd.DataFrame:
    """Tabela do data/MANIFEST.txt (linhas iniciadas por # são metadados)."""
    return pd.read_csv(ARQ_MANIFESTO, sep="\t", comment="#", dtype=str)


def sha256_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        bloco = f.read(1024 * 1024)
        while bloco:
            h.update(bloco)
            bloco = f.read(1024 * 1024)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Regras de tratamento (Seção 5 do enunciado)
# ---------------------------------------------------------------------------

def calendario_periodo(ano_inicio: int = ANO_INICIO, ano_fim: int = ANO_FIM) -> list[int]:
    """Todas as SE esperadas no período (AAAASS), incluindo as SE 53."""
    return [ano * 100 + s
            for ano in range(ano_inicio, ano_fim + 1)
            for s in range(1, mk.semanas_no_ano(ano) + 1)]


def resolver_duplicatas(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Ordena por SE e mantém um único registro por SE.

    Critério (documentado no relatório): entre registros da mesma SE, fica o de
    ``versao_modelo`` mais recente, isto é, a estimativa produzida com mais
    notificações disponíveis. Em empate, fica a última linha do arquivo.

    Retorna (série sem duplicatas, número de linhas descartadas).
    """
    df = df.copy()
    df["SE"] = pd.to_numeric(df["SE"], errors="coerce")
    df = df.dropna(subset=["SE"])
    df["SE"] = df["SE"].astype(int)
    df["_ordem"] = np.arange(len(df))
    chaves = ["SE", "versao_modelo", "_ordem"] if "versao_modelo" in df.columns else ["SE", "_ordem"]
    df = df.sort_values(chaves, kind="mergesort", na_position="first")
    n_antes = len(df)
    df = df.drop_duplicates(subset="SE", keep="last")
    return df.drop(columns="_ordem").reset_index(drop=True), n_antes - len(df)


def limpar_niveis(niveis: pd.Series) -> pd.Series:
    """Converte para float e troca qualquer valor fora de {1, 2, 3, 4} por NaN."""
    n = pd.to_numeric(niveis, errors="coerce").astype(float)
    return n.where(n.isin(NIVEIS))


def eh_elegivel(semanas_por_nivel: dict[int, int], n_transicoes: int) -> bool:
    """Critério da Seção 5: >= 5 semanas em cada nível e >= 400 transições válidas."""
    return (all(int(semanas_por_nivel[k]) >= MIN_SEMANAS_POR_NIVEL for k in NIVEIS)
            and int(n_transicoes) >= MIN_TRANSICOES)


def carregar_serie(geocode: int) -> pd.DataFrame:
    """Série tratada de um município, pronta para as etapas 2 a 8.

    Aplica, nesta ordem: remoção de duplicatas, limpeza dos níveis (fora de
    1..4 vira NaN) e recorte do período 2015–2025. A série sai ordenada por SE.
    """
    serie, _ = resolver_duplicatas(ler_bruto(geocode))
    serie["nivel"] = limpar_niveis(serie["nivel"])
    no_periodo = serie["SE"].isin(set(calendario_periodo()))
    return serie[no_periodo].reset_index(drop=True)
# [/IA]