"""Testes da Etapa 8 (src/etapa8.py)."""

# [IA] Claude Opus 5.5 (Claude Code) – 08/12/2026 – testes da Etapa 8
import math

import numpy as np
import pandas as pd
import pytest

from src import dados
from src import etapa8
from src import markov as mk

P_REF = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])


def simular(P, n, rng):
    """Série de níveis 1..4 simulada a partir de P (começa no nível 1)."""
    x = [0]
    for _ in range(n - 1):
        x.append(int(rng.choice(4, p=P[x[-1]])))
    return np.array(x, dtype=float) + 1


@pytest.fixture(scope="module")
def sinteticos():
    """Dois "municípios" simulados de P_REF no calendário 2015–2025 (com lacunas)."""
    rng = np.random.default_rng(2026)
    se = np.array(dados.calendario_periodo())
    series = {}
    for g in (1, 2):
        niveis = simular(P_REF, len(se), rng)
        niveis[[100, 101, 300]] = np.nan                       # lacunas
        series[g] = (se, niveis)
    return series


# --- (a) separação pela semana de origem ------------------------------------

def test_separacao_pela_semana_de_origem():
    # 2020 tem SE 53. Lacunas: 28 -> 30 e 31 -> 52.
    se = [202025, 202026, 202027, 202028, 202030, 202031, 202052, 202053, 202101]
    niveis = [1, 2, 3, 4, 1, 1, 2, 3, 4]
    C_A, C_B = etapa8.separar_por_semestre(se, niveis)
    esperado_A = np.zeros((4, 4), dtype=int)
    esperado_A[0, 1] = 1        # SE 25 -> 26 (1 -> 2)
    esperado_A[1, 2] = 1        # SE 26 -> 27 (2 -> 3): origem na SE 26, vai para A
    esperado_B = np.zeros((4, 4), dtype=int)
    esperado_B[2, 3] = 2        # SE 27 -> 28 (3 -> 4) e SE 53 -> 2021/01 (3 -> 4)
    esperado_B[0, 0] = 1        # SE 30 -> 31
    esperado_B[1, 2] = 1        # SE 52 -> 53
    np.testing.assert_array_equal(C_A, esperado_A)
    np.testing.assert_array_equal(C_B, esperado_B)
    assert C_A.sum() + C_B.sum() == 6                          # nenhuma transição na lacuna
    np.testing.assert_array_equal(C_A + C_B, mk.contar_transicoes(se, niveis))


def test_separacao_ignora_nivel_nulo():
    C_A, C_B = etapa8.separar_por_semestre([202101, 202102, 202103], [1, np.nan, 1])
    assert C_A.sum() == 0 and C_B.sum() == 0


# --- (a) G² e matriz anual ---------------------------------------------------

def test_G2_a_mao_2x2():
    C_A = np.array([[8, 2], [3, 7]])
    C_B = np.array([[4, 6], [6, 4]])
    # p agregado: linha 1 = (12, 8)/20 ; linha 2 = (9, 11)/20
    esperado = 2 * (8 * math.log(0.8 / 0.6) + 2 * math.log(0.2 / 0.4)
                    + 3 * math.log(0.3 / 0.45) + 7 * math.log(0.7 / 0.55)
                    + 4 * math.log(0.4 / 0.6) + 6 * math.log(0.6 / 0.4)
                    + 6 * math.log(0.6 / 0.45) + 4 * math.log(0.4 / 0.55))
    r = mk.estatistica_G2(C_A, C_B)
    assert r["G2"] == pytest.approx(esperado, abs=1e-12)
    assert r["gl"] == 2
    assert mk.estatistica_G2_contingencia(C_A, C_B) == pytest.approx(esperado, abs=1e-10)


def test_matriz_anual_estocastica_e_dois_caminhos():
    P_B = np.array([
        [0.95, 0.04, 0.01, 0.00],
        [0.30, 0.60, 0.08, 0.02],
        [0.10, 0.20, 0.60, 0.10],
        [0.05, 0.05, 0.30, 0.60],
    ])
    A, A_numpy = etapa8.matriz_anual(P_REF, P_B)
    assert mk.eh_estocastica(A, tol=1e-12)
    np.testing.assert_allclose(A, A_numpy, atol=1e-12)
    np.testing.assert_allclose(A, np.linalg.matrix_power(P_REF, 26) @ np.linalg.matrix_power(P_B, 26),
                               atol=1e-12)


# --- (b) 2ª ordem ------------------------------------------------------------

def test_segunda_ordem(sinteticos):
    se, niveis = sinteticos[1]
    o = etapa8.analisar_ordem(se, niveis, mk.pi_sistema_linear(P_REF))
    assert mk.eh_estocastica(o["P2"], tol=1e-12)
    assert mk.respeita_estrutura_2a_ordem(o["P2"])
    assert o["marginal"].sum() == pytest.approx(1.0, abs=1e-12)
    assert o["C1"].sum() == o["C2"].sum() == o["n"]
    # p_41 = 0 em P_REF: o par (4, 1) nunca ocorre e usa a linha 1 da 1ª ordem
    r = mk.indice_par(4, 1)
    assert r in o["nao_observados"]
    np.testing.assert_allclose(o["P2"][r, [mk.indice_par(1, k) for k in range(1, 5)]], o["P1"][0])


# --- tabelas e verificações --------------------------------------------------

def test_tabelas_e_verificacoes(sinteticos, tmp_path):
    C_A = np.zeros((4, 4), dtype=int)
    C_B = np.zeros((4, 4), dtype=int)
    contagens = {}
    for g, (se, niveis) in sinteticos.items():
        a, b = etapa8.separar_por_semestre(se, niveis)
        C_A += a
        C_B += b
        contagens[g] = mk.contar_transicoes(se, niveis)
    C_total = contagens[1] + contagens[2]
    s = etapa8.analisar_sazonalidade(C_A, C_B, C_total)

    se, niveis = sinteticos[1]
    o = etapa8.analisar_ordem(se, niveis, mk.pi_sistema_linear(mk.estimar_P(contagens[1])))

    municipios = pd.DataFrame({"geocode": [1, 2], "nome": ["Um", "Dois"],
                               "populacao_2022": [10_000, 200_000]})
    tab_mun = etapa8.analisar_municipios(contagens, municipios, [1, 2])

    assert list(etapa8.tabela_G2(s).columns) == ["G2", "G2_contingencia", "diferenca", "gl",
                                                 "quantil_95", "p_valor", "conclusao"]
    assert len(etapa8.tabela_gl_linhas(s)) == 4
    assert len(etapa8.tabela_pi_anual(s)) == 4
    assert len(etapa8.tabela_bic(o)) == 4
    assert len(etapa8.tabela_pi16(o)) == 16 + 4
    assert len(etapa8.tabela_pares_nao_observados(o)) == len(o["nao_observados"])
    assert len(tab_mun) == 2 and {"pi_4", "modulo_lambda2", "m_14", "transicoes"} <= set(tab_mun.columns)
    assert tab_mun["transicoes"].tolist() == [int(contagens[1].sum()), int(contagens[2].sum())]

    etapa8.figura_pi4_populacao(tab_mun, tmp_path / "fig.png")
    assert (tmp_path / "fig.png").exists()

    verificacoes = etapa8.montar_verificacoes(s, C_total, o, tab_mun)
    assert verificacoes["ok"].all(), verificacoes.loc[~verificacoes["ok"]]
# [/IA]
