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
