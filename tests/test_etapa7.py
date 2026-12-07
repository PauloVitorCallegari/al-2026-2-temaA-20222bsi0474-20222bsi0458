"""Testes da Etapa 7 (src/etapa7.py)."""

# [IA] Gemini 4 Neon (Antigravity) – 07/12/2026 – testes da Etapa 7
import numpy as np
import pandas as pd
import pytest

from src import etapa7
from src import markov as mk


def _serie_sintetica(niveis_teste: list[int]) -> pd.DataFrame:
    """Cria uma série pequena com treino (2022) e teste (2023–2024)."""
    se_treino = [202201 + k for k in range(20)]
    # Ciclo que visita todos os 4 estados e garante P_treino ergódica
    niveis_treino = [1, 1, 2, 2, 3, 3, 4, 4, 3, 2, 1, 1, 2, 3, 4, 4, 2, 1, 1, 2]

    se_teste = [202301 + k for k in range(len(niveis_teste))]
    se_todos = se_treino + se_teste
    niveis_todos = niveis_treino + niveis_teste
    return pd.DataFrame({
        "SE": se_todos,
        "data_iniSE": [str(mk.inicio_semana(s)) for s in se_todos],
        "nivel": niveis_todos,
    })


def test_treino_nao_vaza_dados_do_teste():
    """Alterar os níveis de 2023–2025 não pode mudar P_treino nem pi_treino."""
    s1 = _serie_sintetica([1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    s2 = _serie_sintetica([4, 4, 4, 4, 4, 4, 4, 4, 4, 4])

    r1 = etapa7.analisar(s1, horizontes=(1, 4, 8))
    r2 = etapa7.analisar(s2, horizontes=(1, 4, 8))

    np.testing.assert_allclose(r1["P_treino"], r2["P_treino"], atol=1e-15)
    np.testing.assert_allclose(r1["pi_treino"], r2["pi_treino"], atol=1e-15)
    assert r1["treino_se_max"] <= 202252
    assert r1["teste_se_min"] >= 202301


def test_previsoes_somam_1_e_sao_nao_negativas():
    s = _serie_sintetica([1, 2, 2, 3, 4, 4, 3, 2, 1, 1, 2, 4])
    r = etapa7.analisar(s, horizontes=(1, 4, 8))

    assert r["max_desvio_soma"] < 1e-12
    assert r["min_prob"] >= 0.0

    for h in (1, 4, 8):
        preds = etapa7.previsoes_metodos(r["P_treino"], r["pi_treino"], np.array([1, 2, 3, 4]), h)
        for p in preds.values():
            np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-12)
            assert np.all(p >= 0.0)


def test_brier_e_log_score_conferidos_a_mao_incluindo_piso():
    """Teste manual para h = 1 em teste = [1, 1, 4]:
    Pares (X_t, X_{t+1}): (1, 1) e (1, 4) -> T = 2.
    - Persistência prevê e_1 = [1, 0, 0, 0] nos dois pares:
      * par 1 (alvo 1): ||e_1 - e_1||^2 = 0;       -ln(1)    = 0
      * par 2 (alvo 4): ||e_1 - e_4||^2 = 2;       -ln(1e-6) = 6 * ln(10)
      => Brier = (0 + 2) / 2 = 1.0 ; log_score = -ln(1e-6) / 2.
    """
    s = _serie_sintetica([1, 1, 4])
    r = etapa7.analisar(s, horizontes=(1,))
    av = r["avaliacoes"].set_index("metodo")

    assert av.loc["persistencia", "n_pares"] == 2
    assert av.loc["persistencia", "brier"] == pytest.approx(1.0, abs=1e-12)
    assert av.loc["persistencia", "log_score"] == pytest.approx(-np.log(1e-6) / 2.0, abs=1e-12)

    # Climatologia prevê pi_treino nos dois pares
    pi = r["pi_treino"]
    e1 = np.array([1.0, 0.0, 0.0, 0.0])
    e4 = np.array([0.0, 0.0, 0.0, 1.0])
    brier_clim = (np.sum((pi - e1) ** 2) + np.sum((pi - e4) ** 2)) / 2.0
    log_clim = -(np.log(max(pi[0], 1e-6)) + np.log(max(pi[3], 1e-6))) / 2.0
    assert av.loc["climatologia", "brier"] == pytest.approx(brier_clim, abs=1e-12)
    assert av.loc["climatologia", "log_score"] == pytest.approx(log_clim, abs=1e-12)


def test_montar_verificacoes_passa():
    s = _serie_sintetica([1, 2, 3, 4, 4, 3, 2, 1, 1, 2, 3, 4])
    r = etapa7.analisar(s, horizontes=(1, 4, 8))
    ver = etapa7.montar_verificacoes({"serra": r})
    assert bool(ver["ok"].all())
# [/IA]
