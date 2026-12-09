"""Testes da Etapa 1 (src/dados.py e src/etapa1.py) com uma série construída à mão."""

# [IA] Claude Opus 5.5 (Antigravity) – 04/12/2026 – testes da Etapa 1
import numpy as np
import pandas as pd

from src import dados, etapa1
from src import markov as mk


def test_duplicata_mantem_versao_mais_recente():
    df = pd.DataFrame({
        "SE": [202002, 202001, 202001],
        "nivel": [2, 1, 3],
        "versao_modelo": ["2026-01-01", "2025-01-01", "2026-01-01"],
    })
    serie, n_dup = dados.resolver_duplicatas(df)
    assert n_dup == 1
    assert serie["SE"].tolist() == [202001, 202002]
    assert serie["nivel"].tolist() == [3, 2]   # 202001 fica com a versão de 2026


def test_niveis_invalidos_viram_nan():
    n = dados.limpar_niveis(pd.Series([1, 0, 5, "x", 4, None]))
    assert n.isna().tolist() == [False, True, True, True, False, True]


def test_calendario_periodo_tem_574_semanas():
    cal = dados.calendario_periodo()
    assert len(cal) == 574 and cal[0] == 201501 and cal[-1] == 202553
    assert 202053 in cal and 201953 not in cal


def test_auditoria_serie_sintetica():
    """Calendário: 202051, 202052, 202053, 202101, 202102, 202103, 202104.

    - 202052 sem nível (NaN); 202102 ausente (1 lacuna);
    - 202104 duplicada: fica a versão de 2026 (nível 3);
    - 201901 fora do período.
    Transições válidas: 202053->202101 (2->2) e 202103->202104 (4->3) = 2.
    """
    calendario = [202051, 202052, 202053, 202101, 202102, 202103, 202104]
    se = [202051, 202052, 202053, 202101, 202103, 202104, 202104, 201901]
    bruto = pd.DataFrame({
        "SE": se,
        "nivel": [1, np.nan, 2, 2, 4, 3, 4, 1],
        "versao_modelo": ["2026-01-01"] * 5 + ["2026-01-01", "2025-01-01", "2026-01-01"],
        "data_iniSE": [str(mk.inicio_semana(s)) for s in se],
    })
    r = etapa1.auditar_serie(bruto, calendario)

    assert r["semanas_esperadas"] == 7
    assert r["semanas_registradas"] == 6
    assert r["semanas_observadas"] == 5
    assert r["semanas_ausentes"] == 1 and r["lacunas"] == 1
    assert r["semanas_nivel_nulo"] == 1
    assert r["duplicatas"] == 1
    assert r["registros_fora_periodo"] == 1
    assert [r[f"semanas_nivel_{k}"] for k in (1, 2, 3, 4)] == [1, 2, 1, 1]
    assert sum(r[f"semanas_nivel_{k}"] for k in (1, 2, 3, 4)) == r["semanas_observadas"]
    assert r["transicoes_validas"] == 2
    assert r["transicoes_por_datas"] == r["transicoes_validas"]
    assert r["datas_inconsistentes"] == 0
    assert r["elegivel"] is False


def test_contar_lacunas_blocos():
    assert etapa1.contar_lacunas([]) == 0
    assert etapa1.contar_lacunas([202053, 202101, 202105]) == 2   # 202053-202101 é um bloco só

def test_eh_elegivel_limites():
    assert dados.eh_elegivel({1: 5, 2: 5, 3: 5, 4: 5}, 400) is True
    assert dados.eh_elegivel({1: 5, 2: 5, 3: 4, 4: 5}, 400) is False
    assert dados.eh_elegivel({1: 5, 2: 5, 3: 5, 4: 5}, 399) is False


def test_fracao_nivel3_calculo(monkeypatch):
    serie_fake = pd.DataFrame({
        "SE": [202001, 202002, 202003, 202004, 202101, 202102, 202201, 202202],
        "nivel": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, np.nan, 4.0],
    })
    monkeypatch.setattr(dados, "carregar_serie", lambda geocode: serie_fake)
    municipios = pd.DataFrame({"geocode": [3205002], "nome": ["Serra"]})

    frac = etapa1.fracao_nivel3(municipios)
    assert frac.loc[0, "2020"] == 0.5
    assert frac.loc[0, "2021"] == 0.0
    assert frac.loc[0, "2022"] == 1.0
    assert np.isnan(frac.loc[0, "2023"])
# [/IA]