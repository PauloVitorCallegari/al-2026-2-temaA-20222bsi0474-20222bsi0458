"""Núcleo matemático do trabalho: cadeias de Markov dos níveis de alerta.

Este módulo contém apenas matemática pura (sem leitura ou escrita de
arquivos). Todas as funções recebem e devolvem arrays do numpy, o que
permite testá-las isoladamente em tests/test_markov.py.

Convenções
----------
* Estados: níveis de alerta 1, 2, 3 e 4. Na matriz, o nível ``i``
  corresponde ao índice ``i - 1``.
* Distribuições são vetores-linha: pi_(t+1) = pi_t @ P.
* Semana epidemiológica (SE) no formato inteiro AAAASS (ex.: 202053).

Blocos implementados até aqui
-----------------------------
A. Calendário epidemiológico, contagem de transições e estimação de P.
B. Evolução de distribuições e distribuição estacionária por 3 métodos.
"""

# [IA] Claude Opus 5.5 (Claude Code) – 03/12/2026 – blocos A e B de src/markov.py
from datetime import date, timedelta

import numpy as np

N_ESTADOS = 4


# ---------------------------------------------------------------------------
# Bloco A.1 – Calendário epidemiológico
# ---------------------------------------------------------------------------

def inicio_ano_epidemiologico(ano: int) -> date:
    """Domingo em que começa a SE 1 do ano epidemiológico ``ano``.

    Regra do calendário epidemiológico (semanas de domingo a sábado): a
    SE 1 é a semana que contém o dia 4 de janeiro, ou seja, a primeira
    semana com pelo menos 4 dias no ano civil.
    """
    d = date(ano, 1, 4)
    dias_desde_domingo = (d.weekday() + 1) % 7  # weekday(): seg=0 ... dom=6
    return d - timedelta(days=dias_desde_domingo)


def semanas_no_ano(ano: int) -> int:
    """Número de SE do ano epidemiológico (52 ou 53)."""
    return (inicio_ano_epidemiologico(ano + 1) - inicio_ano_epidemiologico(ano)).days // 7


def inicio_semana(se: int) -> date:
    """Domingo de início da semana epidemiológica ``se`` (AAAASS)."""
    ano, semana = divmod(int(se), 100)
    if not 1 <= semana <= semanas_no_ano(ano):
        raise ValueError(f"SE inválida: {se} (o ano {ano} tem {semanas_no_ano(ano)} semanas)")
    return inicio_ano_epidemiologico(ano) + timedelta(weeks=semana - 1)


def indice_semana(se: int) -> int:
    """Converte a SE em um inteiro sequencial.

    Duas semanas são consecutivas no calendário epidemiológico se, e somente
    se, seus índices diferem por exatamente 1. Isso trata automaticamente a
    virada de ano, com ou sem SE 53. (Todo domingo tem ordinal múltiplo de 7.)
    """
    return inicio_semana(se).toordinal() // 7


# ---------------------------------------------------------------------------
# Bloco A.2 – Contagem de transições e estimação
# ---------------------------------------------------------------------------

def contar_transicoes(se, niveis, n_estados: int = N_ESTADOS) -> np.ndarray:
    """Matriz de contagens C = (n_ij) de transições válidas.

    Uma transição (X_t, X_{t+1}) é válida quando as duas semanas são
    consecutivas no calendário epidemiológico e ambas têm nível registrado.
    Semanas ausentes ou com nível nulo (NaN) interrompem a sequência:
    nenhuma transição atravessa uma lacuna.

    Parâmetros
    ----------
    se : sequência de inteiros AAAASS (não precisa estar ordenada).
    niveis : sequência de níveis em {1, ..., n_estados}; NaN = sem registro.

    Levanta ValueError se houver SE repetida: duplicatas devem ser
    resolvidas antes (critério documentado na Etapa 1).
    """
    se = np.asarray(se, dtype=int)
    niveis = np.asarray(niveis, dtype=float)
    if se.shape != niveis.shape:
        raise ValueError("se e niveis devem ter o mesmo tamanho")

    idx = np.array([indice_semana(s) for s in se], dtype=int)
    if len(np.unique(idx)) != len(idx):
        raise ValueError("há semanas epidemiológicas duplicadas")

    ordem = np.argsort(idx)
    idx, niveis = idx[ordem], niveis[ordem]

    validos = ~np.isnan(niveis)
    if not np.all(np.isin(niveis[validos], np.arange(1, n_estados + 1))):
        raise ValueError(f"níveis devem pertencer a 1..{n_estados}")

    C = np.zeros((n_estados, n_estados), dtype=int)
    for t in range(len(idx) - 1):
        consecutivas = idx[t + 1] - idx[t] == 1
        if consecutivas and validos[t] and validos[t + 1]:
            C[int(niveis[t]) - 1, int(niveis[t + 1]) - 1] += 1
    return C


def estimar_P(C, alpha: float = 0.0) -> np.ndarray:
    """Estimador de P a partir das contagens.

    alpha = 0: máxima verossimilhança, p_ij = n_ij / n_i.
    alpha > 0: suavização de Laplace, p_ij = (n_ij + alpha) / (n_i + m*alpha),
    com m = número de estados.
    """
    C = np.asarray(C, dtype=float)
    m = C.shape[1]
    denominador = C.sum(axis=1) + m * alpha
    if np.any(denominador == 0):
        raise ValueError("há estado sem transições observadas; P não é estimável sem suavização")
    return (C + alpha) / denominador[:, None]


def erro_padrao(P, C) -> np.ndarray:
    """Erro-padrão aproximado de cada p_ij: sqrt(p_ij (1 - p_ij) / n_i)."""
    P = np.asarray(P, dtype=float)
    n = np.asarray(C, dtype=float).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(P * (1.0 - P) / n[:, None])


def eh_estocastica(P, tol: float = 1e-12) -> bool:
    """Verifica P >= 0 e P 1 = 1 (cada linha soma 1), com tolerância ``tol``."""
    P = np.asarray(P, dtype=float)
    return bool(np.all(P >= -tol) and np.all(np.abs(P.sum(axis=1) - 1.0) <= tol))


def frequencia_empirica(niveis, n_estados: int = N_ESTADOS) -> np.ndarray:
    """Fração das semanas observadas em cada nível (ignora NaN)."""
    niveis = np.asarray(niveis, dtype=float)
    niveis = niveis[~np.isnan(niveis)].astype(int)
    contagem = np.bincount(niveis - 1, minlength=n_estados)
    return contagem / contagem.sum()


# ---------------------------------------------------------------------------
# Bloco B – Evolução e distribuição estacionária
# ---------------------------------------------------------------------------

def evoluir(pi0, P, n: int) -> np.ndarray:
    """Distribuição após n passos, pela iteração explícita pi <- pi P (Eq. 1)."""
    pi = np.asarray(pi0, dtype=float)
    P = np.asarray(P, dtype=float)
    for _ in range(n):
        pi = pi @ P
    return pi


def pi_sistema_linear(P) -> np.ndarray:
    """Método (i): resolve (P^T - I) pi^T = 0 com a normalização sum(pi) = 1.

    O sistema homogêneo é singular (posto n-1 quando pi é única); a última
    equação é substituída pela normalização, o que torna o sistema
    determinado. numpy.linalg.solve resolve por fatoração LU com
    pivotamento parcial (LAPACK gesv).
    """
    P = np.asarray(P, dtype=float)
    n = P.shape[0]
    A = P.T - np.eye(n)
    A[-1, :] = 1.0
    b = np.zeros(n)
    b[-1] = 1.0
    return np.linalg.solve(A, b)


def pi_potencias(P, pi0=None, tol: float = 1e-12, max_iter: int = 1_000_000):
    """Método (ii): método das potências escrito explicitamente.

    Itera pi_(k+1) = pi_(k) P até ||pi_(k+1) - pi_(k)||_1 < tol.

    Retorna
    -------
    (pi, k) : a distribuição obtida e o número de iterações realizadas.
    """
    P = np.asarray(P, dtype=float)
    n = P.shape[0]
    pi = np.full(n, 1.0 / n) if pi0 is None else np.asarray(pi0, dtype=float)
    for k in range(1, max_iter + 1):
        novo = pi @ P
        if np.abs(novo - pi).sum() < tol:
            return novo, k
        pi = novo
    raise RuntimeError(f"método das potências não convergiu em {max_iter} iterações")


def pi_autovetor(P) -> np.ndarray:
    """Método (iii): autovetor à esquerda de P associado a lambda = 1.

    Autovetores à esquerda de P são autovetores (à direita) de P^T.
    numpy.linalg.eig usa o algoritmo QR sobre a forma de Hessenberg
    (LAPACK geev). O autovetor é normalizado para somar 1.
    """
    P = np.asarray(P, dtype=float)
    valores, vetores = np.linalg.eig(P.T)
    k = np.argmin(np.abs(valores - 1.0))
    v = vetores[:, k]
    if np.max(np.abs(v.imag)) > 1e-12:
        raise ValueError("autovetor de lambda = 1 com parte imaginária não desprezível")
    v = v.real
    return v / v.sum()


def limite_wielandt(n: int) -> int:
    """Limite de Wielandt: se P (n x n) é primitiva, P^k > 0 para k = (n-1)^2 + 1."""
    return (n - 1) ** 2 + 1


def menor_k_primitiva(P, k_max: int | None = None) -> int | None:
    """Menor k com P^k > 0 entrada a entrada, ou None se não existir até k_max.

    Só o padrão de zeros importa, então a potência é feita sobre a matriz
    booleana (P > 0), o que evita falsos zeros por underflow. Por padrão,
    k_max é o limite de Wielandt: se nenhum k até ele serve, P não é primitiva.
    """
    padrao = np.asarray(P) > 0
    n = padrao.shape[0]
    k_max = limite_wielandt(n) if k_max is None else k_max
    atual = padrao.copy()
    for k in range(1, k_max + 1):
        if atual.all():
            return k
        atual = (atual.astype(int) @ padrao.astype(int)) > 0
    return None
# [/IA]
