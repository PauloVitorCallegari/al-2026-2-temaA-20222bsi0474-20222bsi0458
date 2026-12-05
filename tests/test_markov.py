"""Testes de src/markov.py.

Cobrem os valores de conferência da Tabela 1 (P_ref, p. 8 do enunciado),
a concordância entre métodos independentes e propriedades estruturais.
"""

# [IA] Claude Opus 5.5 (Claude Code) – 03/12/2026 – testes dos blocos A e B
import numpy as np
import pytest

from src import markov as mk

TOL_TABELA = 1e-6     # erro absoluto exigido para a Tabela 1
TOL_METODOS = 1e-10   # concordância exigida entre métodos (Etapa 3)

P_REF = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])
PI_REF = np.array([0.498970, 0.205954, 0.174125, 0.120951])
E1 = np.array([1.0, 0, 0, 0])
E4 = np.array([0, 0, 0, 1.0])


# ---------------------------------------------------------------- Bloco A

class TestCalendario:
    def test_anos_com_se53_no_periodo(self):
        anos_53 = [a for a in range(2015, 2026) if mk.semanas_no_ano(a) == 53]
        assert anos_53 == [2020, 2025]

    def test_inicio_semana_conhecido(self):
        # SE 202553 começa em 28/12/2025 (coluna data_iniSE do InfoDengue)
        assert str(mk.inicio_semana(202553)) == "2025-12-28"

    def test_viradas_de_ano_sao_consecutivas(self):
        assert mk.indice_semana(202053) - mk.indice_semana(202052) == 1
        assert mk.indice_semana(202101) - mk.indice_semana(202053) == 1
        assert mk.indice_semana(202001) - mk.indice_semana(201952) == 1

    def test_se53_inexistente_e_rejeitada(self):
        with pytest.raises(ValueError):
            mk.inicio_semana(201953)


class TestContagem:
    def test_serie_pequena_com_lacuna_e_se53(self):
        """Série construída à mão. Transições esperadas:
        202051->202052: 1->1   válida
        202052->202053: 1->2   válida (SE 53)
        202053->202101: 2->2   válida (virada após SE 53)
        202101->202102: 2->3   válida
        202102->202104: --     lacuna (202103 ausente)
        202104->202105: --     nível nulo em 202105
        202105->202106: --     nível nulo em 202105
        202106->202107: 4->4   válida
        """
        se = [202051, 202052, 202053, 202101, 202102, 202104, 202105, 202106, 202107]
        niveis = [1, 1, 2, 2, 3, 3, np.nan, 4, 4]
        esperado = np.zeros((4, 4), dtype=int)
        esperado[0, 0] = esperado[0, 1] = esperado[1, 1] = esperado[1, 2] = esperado[3, 3] = 1
        C = mk.contar_transicoes(se, niveis)
        np.testing.assert_array_equal(C, esperado)
        assert C.sum() == 5

    def test_ordem_de_entrada_nao_importa(self):
        se = [202003, 202001, 202002]
        niveis = [3, 1, 2]
        C = mk.contar_transicoes(se, niveis)
        assert C[0, 1] == 1 and C[1, 2] == 1 and C.sum() == 2

    def test_duplicata_e_detectada(self):
        with pytest.raises(ValueError):
            mk.contar_transicoes([202001, 202001], [1, 2])

    def test_nivel_fora_do_intervalo(self):
        with pytest.raises(ValueError):
            mk.contar_transicoes([202001, 202002], [1, 5])


class TestEstimacao:
    def test_mle_recupera_P_a_partir_de_contagens(self):
        C = np.round(P_REF * 1000).astype(int)
        np.testing.assert_allclose(mk.estimar_P(C), P_REF, atol=1e-15)

    def test_laplace(self):
        C = np.array([[3, 1, 0, 0], [1, 1, 0, 0], [0, 0, 2, 2], [0, 0, 0, 4]])
        P = mk.estimar_P(C, alpha=0.5)
        # linha 1: n_1 = 4, denominador 4 + 4*0.5 = 6
        np.testing.assert_allclose(P[0], [3.5 / 6, 1.5 / 6, 0.5 / 6, 0.5 / 6])
        assert mk.eh_estocastica(P) and np.all(P > 0)

    def test_estado_sem_transicoes_exige_suavizacao(self):
        C = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]])
        with pytest.raises(ValueError):
            mk.estimar_P(C)
        assert mk.eh_estocastica(mk.estimar_P(C, alpha=0.5))

    def test_erro_padrao(self):
        C = np.array([[50, 50, 0, 0], [10, 10, 0, 0], [0, 0, 5, 5], [0, 0, 0, 1]])
        ep = mk.erro_padrao(mk.estimar_P(C), C)
        assert ep[0, 0] == pytest.approx(np.sqrt(0.25 / 100))
        assert ep[3, 3] == 0.0

    def test_P_ref_estocastica(self):
        assert mk.eh_estocastica(P_REF)
        assert not mk.eh_estocastica(P_REF * 1.01)

    def test_produto_de_estocasticas_e_estocastico(self):
        """Proposição 1: PQ é estocástica; logo P^n é estocástica."""
        rng = np.random.default_rng(2026)
        Q = mk.estimar_P(rng.integers(1, 20, size=(4, 4)))
        assert mk.eh_estocastica(P_REF @ Q)
        assert mk.eh_estocastica(np.linalg.matrix_power(P_REF, 52))

    def test_frequencia_empirica(self):
        np.testing.assert_allclose(mk.frequencia_empirica([1, 1, 2, np.nan, 4]),
                                   [0.5, 0.25, 0, 0.25])


# ---------------------------------------------------------------- Bloco B

class TestEstacionaria:
    @pytest.mark.parametrize("metodo", [
        mk.pi_sistema_linear,
        lambda P: mk.pi_potencias(P)[0],
        mk.pi_autovetor,
    ], ids=["sistema", "potencias", "autovetor"])
    def test_tabela1_pi(self, metodo):
        np.testing.assert_allclose(metodo(P_REF), PI_REF, atol=TOL_TABELA)

    def test_tres_metodos_concordam(self):
        pi_s = mk.pi_sistema_linear(P_REF)
        pi_a = mk.pi_autovetor(P_REF)
        assert np.abs(pi_s - pi_a).sum() < TOL_METODOS
        for pi0 in (E1, E4, np.full(4, 0.25)):
            pi_p, _ = mk.pi_potencias(P_REF, pi0)
            assert np.abs(pi_p - pi_s).sum() < TOL_METODOS

    def test_residuo_e_positividade(self):
        pi = mk.pi_sistema_linear(P_REF)
        assert np.abs(pi @ P_REF - pi).sum() < 1e-12
        assert np.all(pi > 0) and pi.sum() == pytest.approx(1.0)

    def test_numero_de_iteracoes_coerente_com_lambda2(self):
        # erro cai como |lambda2|^k: ~ ln(1e-12)/ln(0.869971) ≈ 198 iterações
        _, k = mk.pi_potencias(P_REF, E1)
        assert 150 < k < 260

    def test_tabela1_e1_P4(self):
        np.testing.assert_allclose(mk.evoluir(E1, P_REF, 4),
                                   [0.728667, 0.172331, 0.077617, 0.021385],
                                   atol=TOL_TABELA)

    def test_tabela1_distancia_e1_P20(self):
        dist = np.abs(mk.evoluir(E1, P_REF, 20) - PI_REF).sum()
        assert dist == pytest.approx(0.045556, abs=TOL_TABELA)


class TestPrimitividade:
    def test_tabela1_menor_k(self):
        assert mk.menor_k_primitiva(P_REF) == 2

    def test_wielandt(self):
        assert mk.limite_wielandt(4) == 10

    def test_matriz_periodica_nao_e_primitiva(self):
        permutacao = np.array([[0, 1.0], [1.0, 0]])
        assert mk.menor_k_primitiva(permutacao) is None
# [/IA]


# [IA] Claude Opus 5.5 (Claude Code) – 03/12/2026 – testes dos blocos C a F
from scipy import stats as _stats  # noqa: E402

M_JJ_REF = np.array([2.004128, 4.855455, 5.743011, 8.267802])


def _semanas(n, inicio=202001):
    """n semanas consecutivas a partir de ``inicio`` (dentro de 2020)."""
    return [inicio + k for k in range(n)]


class TestSegmentos:
    def test_lacuna_e_nan_separam_segmentos(self):
        se = [202001, 202002, 202004, 202005, 202006, 202007]
        niveis = [1, 2, 3, np.nan, 4, 4]
        assert mk.segmentos(se, niveis) == [[1, 2], [3], [4, 4]]


# ---------------------------------------------------------------- Bloco C

class TestEspectro:
    def test_tabela1_espectro(self):
        lam = mk.espectro(P_REF)
        assert np.max(np.abs(lam.imag)) < 1e-12
        np.testing.assert_allclose(lam.real, [1, 0.869971, 0.618816, 0.461213],
                                   atol=TOL_TABELA)

    def test_tabela1_meia_vida(self):
        assert mk.meia_vida(P_REF) == pytest.approx(4.976086, abs=TOL_TABELA)

    def test_traco_e_determinante(self):
        lam = mk.espectro(P_REF)
        assert abs(lam.sum() - np.trace(P_REF)) < 1e-10
        assert abs(np.prod(lam) - np.linalg.det(P_REF)) < 1e-10

    def test_P52_dois_metodos_concordam(self):
        A = mk.potencia_quadrados(P_REF, 52)
        B = mk.potencia_diagonal(P_REF, 52)
        assert np.abs(A - B).sum(axis=0).max() < 1e-10   # ||A - B||_1
        np.testing.assert_allclose(A, np.linalg.matrix_power(P_REF, 52), atol=1e-14)
        assert mk.eh_estocastica(A, tol=1e-10)

    @pytest.mark.parametrize("n", [0, 1, 2, 3, 7, 16, 31])
    def test_quadrados_sucessivos_pequenos(self, n):
        np.testing.assert_allclose(mk.potencia_quadrados(P_REF, n),
                                   np.linalg.matrix_power(P_REF, n), atol=1e-14)

    def test_kappa_V(self):
        *_, kappa = mk.diagonalizar(P_REF)
        assert 1 <= kappa < 1e3

    def test_curvas_convergencia(self):
        D = mk.curvas_convergencia(P_REF, PI_REF, 80)
        assert D[0, 20] == pytest.approx(0.045556, abs=TOL_TABELA)
        # razão assintótica entre passos consecutivos tende a |lambda2|
        assert D[0, 61] / D[0, 60] == pytest.approx(0.869971, abs=1e-3)


# ---------------------------------------------------------------- Bloco D

class TestPrimeiraPassagem:
    def test_tabela1_m14_m41(self):
        M = mk.primeira_passagem_sistemas(P_REF)
        assert M[0, 3] == pytest.approx(46.873065, abs=TOL_TABELA)
        assert M[3, 0] == pytest.approx(17.035647, abs=TOL_TABELA)

    def test_tabela1_kac(self):
        M = mk.primeira_passagem_sistemas(P_REF)
        np.testing.assert_allclose(np.diag(M), M_JJ_REF, atol=TOL_TABELA)
        pi = mk.pi_sistema_linear(P_REF)
        assert np.max(np.abs(np.diag(M) - 1 / pi)) < 1e-10

    def test_sistemas_e_Z_concordam(self):
        M1 = mk.primeira_passagem_sistemas(P_REF)
        M2 = mk.primeira_passagem_Z(P_REF)
        assert np.max(np.abs(M1 - M2)) < 1e-10

    def test_permanencia_media(self):
        np.testing.assert_allclose(mk.permanencia_media(P_REF),
                                   [10, 1 / 0.35, 1 / 0.35, 4])

    def test_pmf_geometrica_soma_1(self):
        assert mk.pmf_geometrica(0.75, np.arange(1, 500)).sum() == pytest.approx(1.0)

    def test_corridas_excluem_censuradas(self):
        # segmento 1: (1,2)c (2,3) (1,1) (4,2) (1,2)c ; segmento 2: (3,2)c (4,1) (3,1)c
        se = _semanas(10) + [202012, 202013, 202014, 202015]
        niveis = [1, 1, 2, 2, 2, 1, 4, 4, 1, 1] + [3, 3, 4, 3]
        d = mk.corridas_completas(se, niveis)
        assert d[1].tolist() == [1]
        assert d[2].tolist() == [3]
        assert d[3].tolist() == []
        assert d[4].tolist() == [2, 1]

    def test_primeira_passagem_empirica(self):
        # de 1 para 4 em [1,2,1,4,4,1,1]: t=0 -> 3, t=2 -> 1; t=5,6 censuradas
        tempos = mk.primeira_passagem_empirica(_semanas(7), [1, 2, 1, 4, 4, 1, 1], 1, 4)
        assert tempos.tolist() == [1, 3]


# ---------------------------------------------------------------- Bloco E

class TestAbsorvente:
    def test_tabela1_t_e_variancia(self):
        r = mk.absorvente(P_REF, transientes=[1, 2, 3], absorventes=[4])
        np.testing.assert_allclose(r["t"], [46.873065, 39.473684, 26.470588], atol=TOL_TABELA)
        np.testing.assert_allclose(r["var"], [1788.363542, 1732.320352, 1427.271899],
                                   atol=TOL_TABELA)

    def test_tabela1_B(self):
        r = mk.absorvente(P_REF, transientes=[2, 3], absorventes=[1, 4])
        np.testing.assert_allclose(r["B"], [[0.742718, 0.257282], [0.461165, 0.538835]],
                                   atol=TOL_TABELA)
        np.testing.assert_allclose(r["B"].sum(axis=1), 1.0, atol=1e-12)   # B1 = 1

    def test_t_coincide_com_m_i4(self):
        r = mk.absorvente(P_REF, [1, 2, 3], [4])
        M = mk.primeira_passagem_sistemas(P_REF)
        np.testing.assert_allclose(r["t"], M[:3, 3], atol=1e-10)

    def test_neumann_converge_para_inversa(self):
        r = mk.absorvente(P_REF, [1, 2, 3], [4])
        erros = [np.abs(mk.neumann(r["Q"], K) - r["N"]).max() for K in (10, 100, 1000, 3000)]
        assert all(a > b for a, b in zip(erros, erros[1:]))
        assert erros[-1] < 1e-10

    def test_episodios(self):
        # [1,2,3,2,4 | 1,2,1 | 1,2,3]: termina em 4, termina em 1, censurado
        finais = mk.episodios(_semanas(11), [1, 2, 3, 2, 4, 1, 2, 1, 1, 2, 3])
        assert finais.tolist() == [4, 1]

    @pytest.mark.parametrize("k,n", [(5, 20), (0, 10), (37, 40)])
    def test_wilson_igual_scipy(self, k, n):
        ref = _stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        assert mk.ic_wilson(k, n) == pytest.approx((ref.low, ref.high), abs=1e-12)


# ---------------------------------------------------------------- Bloco F

class TestPrevisao:
    def test_pares_horizonte(self):
        se = _semanas(5)
        niveis = [1, 2, np.nan, 4, 1]
        o, x0, xh = mk.pares_horizonte(se, niveis, 2)
        assert o.tolist() == [202002] and x0.tolist() == [2] and xh.tolist() == [4]
        _, x0, xh = mk.pares_horizonte(se, niveis, 1)
        assert list(zip(x0, xh)) == [(1, 2), (4, 1)]

    def test_previsoes_somam_1(self):
        for h in (1, 4, 8):
            p = mk.prever(P_REF, [1, 2, 3, 4], h)
            np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(mk.prever(P_REF, [1], 4)[0],
                                   [0.728667, 0.172331, 0.077617, 0.021385], atol=TOL_TABELA)

    def test_brier_e_log_score(self):
        p = np.array([[0.5, 0.5, 0, 0], [0, 0, 0, 1.0]])
        assert mk.brier(p, [1, 4]) == pytest.approx(0.25)          # (0.5 + 0)/2
        assert mk.log_score(p, [1, 4]) == pytest.approx(-np.log(0.5) / 2)
        assert mk.log_score(p, [3, 4]) == pytest.approx(-np.log(1e-6) / 2)   # piso


class TestHomogeneidadeOrdem:
    def test_G2_nulo_para_periodos_proporcionais(self):
        C = np.array([[8, 2, 0, 0], [1, 6, 3, 0], [0, 2, 5, 3], [0, 0, 4, 6]])
        r = mk.estatistica_G2(C, 3 * C)
        assert r["G2"] == pytest.approx(0.0, abs=1e-10)
        assert r["gl"] == 1 + 2 + 2 + 1

    def test_G2_duas_implementacoes(self):
        rng = np.random.default_rng(2026)
        C_A = rng.integers(0, 30, size=(4, 4))
        C_B = rng.integers(0, 30, size=(4, 4))
        C_A[0, 3] = C_B[0, 3] = 0   # zero estrutural
        g1 = mk.estatistica_G2(C_A, C_B)["G2"]
        g2 = mk.estatistica_G2_contingencia(C_A, C_B)
        assert g1 == pytest.approx(g2, rel=1e-10)

    def test_contagem_2a_ordem_e_colapso(self):
        se = [202001, 202002, 202003, 202005, 202006]   # lacuna em 202004
        C2 = mk.contar_transicoes_2a_ordem(se, [1, 1, 2, 3, 4])
        assert C2.sum() == 1
        assert C2[mk.indice_par(1, 1), mk.indice_par(1, 2)] == 1
        C1 = mk.colapsar_2a_ordem(C2)
        assert C1[0, 1] == 1 and C1.sum() == 1

    def test_2a_ordem_vinda_de_1a_ordem(self):
        """Sem dados, P2[(i,j),(j,k)] = p_jk: a marginal estacionária é pi."""
        P2 = mk.estimar_P_2a_ordem(np.zeros((16, 16)), P_REF)
        assert mk.eh_estocastica(P2)
        assert mk.respeita_estrutura_2a_ordem(P2)
        pi16 = mk.pi_sistema_linear(P2)
        np.testing.assert_allclose(mk.marginal_2a_ordem(pi16), PI_REF, atol=TOL_TABELA)

    def test_estrutura_violada_e_detectada(self):
        P2 = mk.estimar_P_2a_ordem(np.zeros((16, 16)), P_REF)
        P2[mk.indice_par(1, 2), mk.indice_par(3, 3)] = 0.01
        assert not mk.respeita_estrutura_2a_ordem(P2)

    def test_mle_maximiza_verossimilhanca(self):
        C = np.array([[8, 2, 0, 0], [1, 6, 3, 0], [0, 2, 5, 3], [0, 0, 4, 6]])
        ll_mle = mk.log_verossimilhanca(C, mk.estimar_P(C))
        ll_lap = mk.log_verossimilhanca(C, mk.estimar_P(C, alpha=0.5))
        assert ll_mle > ll_lap

    def test_parametros_e_bic(self):
        C = np.round(P_REF * 100).astype(int)
        assert mk.parametros_livres(C) == 2 + 3 + 3 + 2
        assert mk.bic(-100.0, 10, 500) == pytest.approx(200 + 10 * np.log(500))
# [/IA]
