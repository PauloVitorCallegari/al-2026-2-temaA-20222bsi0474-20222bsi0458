"""Testes da Etapa 4 (src/etapa4.py)."""

# [IA] Claude Opus 5.5 (Claude Code) – 07/12/2026 – testes da Etapa 4
import numpy as np
import pytest

from src import etapa4

P_REF = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])


@pytest.fixture(scope="module")
def r_ref():
    return etapa4.analisar(P_REF)


def test_tabela1_espectro_e_meia_vida(r_ref):
    np.testing.assert_allclose(np.abs(r_ref["espectro"]), [1, 0.869971, 0.618816, 0.461213],
                               atol=1e-6)
    assert r_ref["lambda2_mod"] == pytest.approx(0.869971, abs=1e-6)
    assert r_ref["meia_vida"] == pytest.approx(4.976086, abs=1e-6)
    assert not r_ref["lambda2_complexo"]


def test_traco_determinante_e_P52(r_ref):
    assert r_ref["erro_traco"] < 1e-10 and r_ref["erro_det"] < 1e-10
    assert r_ref["dif_Pn"] < 1e-10
    np.testing.assert_allclose(r_ref["Pn_quadrados"], np.linalg.matrix_power(P_REF, 52), atol=1e-14)
    assert r_ref["kappa1_V"] >= 1


def test_curvas_e_envelope(r_ref):
    D = r_ref["curvas"]
    assert D[0, 20] == pytest.approx(0.045556, abs=1e-6)          # Tabela 1
    n = np.arange(D.shape[1])
    referencia = r_ref["C_ref"] * r_ref["lambda2_mod"] ** n
    assert np.all(D[:, 10:] <= referencia[10:] * (1 + 1e-12))       # reta é envelope
    assert r_ref["taxa_empirica"] == pytest.approx(0.869971, abs=1e-3)


def test_autovalores_complexos():
    """P = 0,5 I + 0,5 (permutação cíclica de 3 estados): λ = 1 e 0,5 + 0,5 ω (complexos)."""
    ciclo = np.array([[0, 1.0, 0], [0, 0, 1.0], [1.0, 0, 0]])
    P = 0.5 * np.eye(3) + 0.5 * ciclo
    r = etapa4.analisar(P, n_max=40)
    assert r["lambda2_complexo"]
    assert r["lambda2_mod"] == pytest.approx(0.5, abs=1e-12)
    assert r["dif_Pn"] < 1e-10                                      # V Λⁿ V⁻¹ continua real
    np.testing.assert_allclose(r["pi"], [1 / 3] * 3, atol=1e-12)
# [/IA]
