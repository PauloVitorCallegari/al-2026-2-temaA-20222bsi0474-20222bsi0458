"""Testes da Etapa 5 (src/etapa5.py)."""

# [IA] Gemini (Antigravity) – 07/12/2026 – testes da Etapa 5
import numpy as np
import pandas as pd
import pytest

from src import etapa5
from src import markov as mk

P_REF = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])
M_JJ_REF = np.array([2.004128, 4.855455, 5.743011, 8.267802])

EMPIRICOS_VAZIOS = {
    "corridas": {k: np.array([], dtype=int) for k in (1, 2, 3, 4)},
    "passagens": {(1, 4): np.array([], dtype=int), (4, 1): np.array([], dtype=int)},
    "censuradas": {(1, 4): 0, (4, 1): 0},
}


def test_analisar_reproduz_tabela1_kac_e_concordancia():
    r = etapa5.analisar(P_REF, EMPIRICOS_VAZIOS)
    M = r["M_sistemas"]

    # Valores da Tabela 1 (p. 8) com erro absoluto < 1e-6
    assert M[0, 3] == pytest.approx(46.873065, abs=1e-6)
    assert M[3, 0] == pytest.approx(17.035647, abs=1e-6)
    np.testing.assert_allclose(np.diag(M), M_JJ_REF, atol=1e-6)

    # Permanência média 1 / (1 - p_ii)
    np.testing.assert_allclose(
        r["permanencia_teorica"], [10.0, 1.0 / 0.35, 1.0 / 0.35, 4.0], atol=1e-12
    )

    # Concordância sistemas 3x3 x matriz fundamental Z e fórmula de Kac até 1e-10
    assert r["max_diff_M"] < 1e-10
    assert r["max_erro_kac"] < 1e-10
    np.testing.assert_allclose(r["M_sistemas"], r["M_Z"], atol=1e-10)
    np.testing.assert_allclose(np.diag(M), 1.0 / r["pi"], atol=1e-10)


def test_extrair_empiricos_serie_sintetica_e_separacao_por_municipio():
    """Série construída à mão com dois municípios independentes.

    Município A: [1, 1, 4, 4, 1, 2, 4, 1] (SE 202001..202008)
      - corridas completas (exclui primeira e última):
        (4, dur=2), (1, dur=1), (2, dur=1), (4, dur=1)
      - primeira passagem 1->4: t=0->2 (2), t=1->2 (1), t=4->6 (2) => [1, 2, 2] (t=7 censurada)
      - primeira passagem 4->1: t=2->4 (2), t=3->4 (1), t=6->7 (1) => [1, 1, 2] (0 censuradas)

    Município B: [4, 4, 4, 1] (SE 202001..202004)
      - corridas completas: nenhuma (só primeira e última, ambas censuradas)
      - primeira passagem 1->4: nenhuma (t=3 censurada)
      - primeira passagem 4->1: t=0->3 (3), t=1->3 (2), t=2->3 (1) => [1, 2, 3] (0 censuradas)
    """
    serie_a = pd.DataFrame({
        "SE": [202001 + k for k in range(8)],
        "nivel": [1, 1, 4, 4, 1, 2, 4, 1],
    })
    serie_b = pd.DataFrame({
        "SE": [202001 + k for k in range(4)],
        "nivel": [4, 4, 4, 1],
    })

    emp = etapa5.extrair_empiricos_series([serie_a, serie_b])

    assert sorted(emp["corridas"][1].tolist()) == [1]
    assert sorted(emp["corridas"][2].tolist()) == [1]
    assert emp["corridas"][3].tolist() == []
    assert sorted(emp["corridas"][4].tolist()) == [1, 2]

    assert sorted(emp["passagens"][(1, 4)].tolist()) == [1, 2, 2]
    assert sorted(emp["passagens"][(4, 1)].tolist()) == [1, 1, 1, 2, 2, 3]
    assert emp["censuradas"][(1, 4)] == 2
    assert emp["censuradas"][(4, 1)] == 0


def test_tabelas_e_verificacoes_etapa5():
    emp = {
        "corridas": {
            1: np.array([2, 3]),
            2: np.array([1, 2]),
            3: np.array([1]),
            4: np.array([1, 1, 2, 4]),
        },
        "passagens": {
            (1, 4): np.array([10, 20, 30]),
            (4, 1): np.array([5, 15]),
        },
        "censuradas": {(1, 4): 5, (4, 1): 0},
    }
    r = etapa5.analisar(P_REF, emp)
    resultados = {"serra": r}

    ver = etapa5.montar_verificacoes(resultados)
    assert bool(ver["ok"].all())

    df_perm = etapa5.tabela_permanencia(resultados)
    assert len(df_perm) == 4
    assert df_perm.loc[df_perm["nivel"] == 4, "media_observada"].iloc[0] == pytest.approx(2.0)

    df_dur = etapa5.tabela_duracoes_nivel4(resultados)
    assert len(df_dur) == 4  # durações 1..4
    assert df_dur["freq_observada"].sum() == pytest.approx(1.0)
    np.testing.assert_allclose(
        df_dur["prob_geometrica"],
        mk.pmf_geometrica(P_REF[3, 3], np.arange(1, 5)),
        atol=1e-12,
    )

    df_kac = etapa5.tabela_kac(resultados)
    assert len(df_kac) == 4
    assert (df_kac["erro_abs_kac"] < 1e-10).all()

    df_emp = etapa5.tabela_primeira_passagem_empirica(resultados)
    assert len(df_emp) == 2
    linha_14 = df_emp[(df_emp["de"] == 1) & (df_emp["para"] == 4)].iloc[0]
    assert linha_14["n_censuradas"] == 5
    assert linha_14["media_observada"] == pytest.approx(20.0)
    assert linha_14["teorico_m_ij"] == pytest.approx(46.873065, abs=1e-6)
# [/IA]
