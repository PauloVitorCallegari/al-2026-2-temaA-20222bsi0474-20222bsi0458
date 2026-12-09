"""Testes da Etapa 3 (src/etapa3.py)."""

# [IA] Gemini 4 Neon (Antigravity) – 05/12/2026 – testes da Etapa 3
import numpy as np
import pytest

from src import etapa3

P_REF = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])
PI_REF = np.array([0.498970, 0.205954, 0.174125, 0.120951])


def test_analisar_reproduz_tabela1_e_concordancia():
    r = etapa3.analisar(P_REF, freq_emp=PI_REF)

    np.testing.assert_allclose(r["pi"], PI_REF, atol=1e-6)
    assert r["max_diff_metodos"] < 1e-10
    assert r["max_residuo"] < 1e-10
    assert r["menor_k"] == 2
    assert r["limite_wielandt"] == 10
    assert r["min_entrada_Pk"] > 0
    assert r["lambda2_mod"] == pytest.approx(0.869971, abs=1e-6)

    for ponto in ("e1", "e4", "uniforme"):
        info = r["metodos"][f"potencias_{ponto}"]
        assert info["iteracoes"] > 0
        np.testing.assert_allclose(info["pi"], PI_REF, atol=1e-6)


def test_diferenca_pi_e_frequencia_empirica():
    freq = np.array([0.60, 0.20, 0.10, 0.10])
    r = etapa3.analisar(P_REF, freq_emp=freq)
    esperado = float(np.abs(r["pi"] - freq).sum())
    assert r["dist_pi_empirica"] == pytest.approx(esperado, abs=1e-12)


def test_verificacoes_passam_para_P_ref():
    r = etapa3.analisar(P_REF, freq_emp=PI_REF)
    ver = etapa3.montar_verificacoes({"serra": r})
    assert bool(ver["ok"].all())


def test_tabelas_tem_colunas_e_tamanhos_esperados():
    r = etapa3.analisar(P_REF, freq_emp=PI_REF)
    resultados = {"serra": r}

    df_met = etapa3.tabela_pi_metodos(resultados)
    assert len(df_met) == 5  # sistema, 3 potencias, autovetor

    df_it = etapa3.tabela_iteracoes(resultados)
    assert len(df_it) == 3   # e1, e4, uniforme

    df_prim = etapa3.tabela_primitividade(resultados)
    assert len(df_prim) == 1 and bool(df_prim.loc[0, "primitiva"]) is True

    df_emp = etapa3.tabela_pi_vs_empirica(resultados)
    assert len(df_emp) == 4
# [/IA]