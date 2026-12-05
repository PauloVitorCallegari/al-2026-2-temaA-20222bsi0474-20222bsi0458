"""Testes da Etapa 2 (src/etapa2.py)."""

# [IA] Claude Opus 5.5 (Claude Code) – 04/12/2026 – testes da Etapa 2
import numpy as np
import pytest

from src import etapa2
from src import markov as mk

P_REF = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])


def test_agregado_e_soma_das_contagens():
    contagens = {1: np.eye(4, dtype=int), 2: 2 * np.ones((4, 4), dtype=int)}
    np.testing.assert_array_equal(etapa2.agregar(contagens), np.eye(4) + 2)


def test_analisar_contagens_proporcionais_a_P_ref():
    C = np.round(P_REF * 1000).astype(int)
    r = etapa2.analisar(C)
    np.testing.assert_allclose(r["P"], P_REF, atol=1e-15)
    assert mk.eh_estocastica(r["P"]) and mk.eh_estocastica(r["P_alpha"])
    np.testing.assert_allclose(r["pi"], [0.498970, 0.205954, 0.174125, 0.120951], atol=1e-6)
    # Laplace preenche os zeros e altera pouco pi quando há muitas transições
    assert np.all(r["P_alpha"] > 0)
    assert 0 < r["dist_pi"] < 1e-2
    assert r["dist_pi"] == pytest.approx(np.abs(r["pi"] - r["pi_alpha"]).sum())


def test_assimetria_linhas_somam_1():
    a = etapa2.assimetria(P_REF)
    np.testing.assert_allclose(a[["subir", "permanecer", "descer"]].sum(axis=1), 1.0)
    linha2 = a.set_index("nivel").loc[2]
    assert linha2["subir"] == pytest.approx(0.15)
    assert linha2["descer"] == pytest.approx(0.20)
    assert linha2["salto_2_ou_mais"] == pytest.approx(0.02)   # 2 -> 4


def test_zeros():
    C = np.round(P_REF * 100).astype(int)
    assert etapa2.zeros(C) == [(1, 4), (4, 1)]
# [/IA]
