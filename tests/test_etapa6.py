"""Testes da Etapa 6 (src/etapa6.py)."""

# [IA] Claude Opus 5.5 (Claude Code) – 07/12/2026 – testes da Etapa 6
import numpy as np
import pytest

from src import etapa6

P_REF = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])


@pytest.fixture(scope="module")
def r_ref():
    return etapa6.analisar(P_REF)


def test_tabela1_t_var_B(r_ref):
    a, b = r_ref["a_vermelho_absorvente"], r_ref["b_verde_ou_vermelho"]
    np.testing.assert_allclose(a["t"], [46.873065, 39.473684, 26.470588], atol=1e-6)
    np.testing.assert_allclose(a["var"], [1788.363542, 1732.320352, 1427.271899], atol=1e-6)
    np.testing.assert_allclose(b["B"], [[0.742718, 0.257282], [0.461165, 0.538835]], atol=1e-6)
    np.testing.assert_allclose(b["B"].sum(axis=1), 1.0, atol=1e-12)


def test_t_igual_primeira_passagem(r_ref):
    np.testing.assert_allclose(r_ref["a_vermelho_absorvente"]["t"], r_ref["M"][:3, 3], atol=1e-10)


def test_neumann_monotona_e_converge(r_ref):
    for nome in etapa6.CENARIOS:
        x = r_ref[nome]
        erros = x["erros_neumann"]
        assert np.all(np.diff(erros) <= 1e-15)          # erro não cresce (Q >= 0)
        assert erros[-1] < 1e-10 and x["erro_neumann_final"] < 1e-10
        assert x["m_contracao"] is not None and x["raio_espectral_Q"] < 1


def test_resumir_episodios():
    finais = np.array([4, 1, 1, 4, 1])
    r = etapa6.resumir_episodios(finais, B_2_4=0.3)
    assert (r["n_episodios"], r["n_terminam_em_4"], r["n_terminam_em_1"]) == (5, 2, 3)
    assert r["proporcao_4"] == pytest.approx(0.4)
    assert r["ic95_inf"] < 0.3 < r["ic95_sup"] and r["B_dentro_do_ic"]
# [/IA]
