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

Blocos
------
A. Calendário epidemiológico, contagem de transições e estimação de P (E1, E2).
B. Evolução de distribuições e distribuição estacionária por 3 métodos (E3).
C. Espectro, meia-vida e potências de P por 2 métodos (E4).
D. Permanência, corridas e primeira passagem por 2 métodos (E5).
E. Cadeia absorvente, série de Neumann e episódios empíricos (E6).
F. Previsão, pontuações, teste G², cadeia de 2ª ordem e BIC (E7, E8).
"""

# [IA] Claude Opus 5.5 (Claude Code) – 03/12/2026 – blocos A e B de src/markov.py
from datetime import date, timedelta

import numpy as np
from scipy import stats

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


# [IA] Claude Opus 5.5 (Claude Code) – 03/12/2026 – blocos C a F de src/markov.py

# ---------------------------------------------------------------------------
# Auxiliar – segmentos de semanas consecutivas
# ---------------------------------------------------------------------------

def segmentos(se, niveis) -> list[list[int]]:
    """Divide a série em segmentos maximais de semanas consecutivas com nível.

    Cada segmento é a lista de níveis (inteiros) de um trecho sem lacunas.
    Lacunas no calendário e níveis nulos (NaN) encerram o segmento. As
    análises de corridas, primeira passagem empírica, episódios e cadeia de
    2ª ordem operam dentro dos segmentos, nunca atravessando lacunas.
    """
    se = np.asarray(se, dtype=int)
    niveis = np.asarray(niveis, dtype=float)
    idx = np.array([indice_semana(s) for s in se], dtype=int)
    if len(np.unique(idx)) != len(idx):
        raise ValueError("há semanas epidemiológicas duplicadas")
    ordem = np.argsort(idx)
    idx, niveis = idx[ordem], niveis[ordem]

    resultado, atual, anterior = [], [], None
    for i, nivel in zip(idx, niveis):
        if np.isnan(nivel):
            anterior = None
            continue
        if anterior is None or i - anterior != 1:
            if atual:
                resultado.append(atual)
            atual = []
        atual.append(int(nivel))
        anterior = i
    if atual:
        resultado.append(atual)
    return resultado


# ---------------------------------------------------------------------------
# Bloco C – Espectro e potências (Etapa 4)
# ---------------------------------------------------------------------------

def espectro(P) -> np.ndarray:
    """Autovalores de P ordenados por módulo decrescente (podem ser complexos).

    numpy.linalg.eigvals: redução à forma de Hessenberg e algoritmo QR com
    deslocamentos (LAPACK geev).
    """
    valores = np.linalg.eigvals(np.asarray(P, dtype=float))
    return valores[np.argsort(-np.abs(valores), kind="stable")]


def modulo_lambda2(P) -> float:
    """Segundo maior módulo do espectro, |lambda_2|."""
    return float(np.abs(espectro(P)[1]))


def meia_vida(P) -> float:
    """Meia-vida n_1/2 = ln(1/2) / ln|lambda_2|, em semanas.

    Número de passos para a distância à distribuição estacionária cair à
    metade, segundo a taxa assintótica |lambda_2|^n.
    """
    return float(np.log(0.5) / np.log(modulo_lambda2(P)))


def potencia_quadrados(P, n: int) -> np.ndarray:
    """P^n por quadrados sucessivos, escrito explicitamente.

    Usa a expansão binária de n: P^n = produto de P^(2^b) para os bits b
    iguais a 1. São O(log n) multiplicações em vez de n - 1.
    """
    P = np.asarray(P, dtype=float)
    resultado = np.eye(P.shape[0])
    base = P.copy()
    expoente = int(n)
    while expoente > 0:
        if expoente & 1:
            resultado = resultado @ base
        base = base @ base
        expoente >>= 1
    return resultado


def diagonalizar(P):
    """P = V Lambda V^{-1}.

    Retorna (autovalores, V, V^{-1}, kappa_1(V)), com
    kappa_1(V) = ||V||_1 ||V^{-1}||_1. Um kappa alto indica autovetores quase
    dependentes (P próxima de não diagonalizável) e perda de precisão.
    """
    valores, V = np.linalg.eig(np.asarray(P, dtype=float))
    V_inv = np.linalg.inv(V)
    kappa = np.linalg.norm(V, 1) * np.linalg.norm(V_inv, 1)
    return valores, V, V_inv, float(kappa)


def potencia_diagonal(P, n: int) -> np.ndarray:
    """P^n = V Lambda^n V^{-1}. Descarta a parte imaginária residual."""
    valores, V, V_inv, _ = diagonalizar(P)
    Pn = V @ np.diag(valores ** n) @ V_inv
    if np.max(np.abs(Pn.imag)) > 1e-10:
        raise ValueError("P^n com parte imaginária não desprezível")
    return Pn.real


def curvas_convergencia(P, pi, n_max: int) -> np.ndarray:
    """D[i, n] = ||e_i P^n - pi||_1 para n = 0, ..., n_max (iteração explícita)."""
    P = np.asarray(P, dtype=float)
    pi = np.asarray(pi, dtype=float)
    m = P.shape[0]
    D = np.zeros((m, n_max + 1))
    for i in range(m):
        v = np.eye(m)[i]
        for n in range(n_max + 1):
            D[i, n] = np.abs(v - pi).sum()
            v = v @ P
    return D


# ---------------------------------------------------------------------------
# Bloco D – Permanência e primeira passagem (Etapa 5)
# ---------------------------------------------------------------------------

def permanencia_media(P) -> np.ndarray:
    """Permanência média em cada nível: 1 / (1 - p_ii) (média da geométrica)."""
    return 1.0 / (1.0 - np.diag(np.asarray(P, dtype=float)))


def pmf_geometrica(p_ii: float, d) -> np.ndarray:
    """Pr(duração = d) = p_ii^(d-1) (1 - p_ii), d = 1, 2, ..."""
    d = np.asarray(d, dtype=float)
    return p_ii ** (d - 1) * (1.0 - p_ii)


def corridas_completas(se, niveis, n_estados: int = N_ESTADOS) -> dict[int, np.ndarray]:
    """Durações das corridas (semanas seguidas no mesmo nível), por nível.

    Exclui corridas censuradas: a primeira e a última de cada segmento, pois
    não se sabe quando começaram (início da série ou lacuna antes) ou quando
    terminariam (fim da série ou lacuna depois).
    """
    duracoes = {k: [] for k in range(1, n_estados + 1)}
    for seg in segmentos(se, niveis):
        corridas = []  # (nível, duração)
        for nivel in seg:
            if corridas and corridas[-1][0] == nivel:
                corridas[-1][1] += 1
            else:
                corridas.append([nivel, 1])
        for nivel, dur in corridas[1:-1]:
            duracoes[nivel].append(dur)
    return {k: np.array(v, dtype=int) for k, v in duracoes.items()}


def primeira_passagem_sistemas(P) -> np.ndarray:
    """Matriz M = (m_ij) resolvendo um sistema (n-1)x(n-1) por estado-alvo j.

    Para i != j, a condição sobre o primeiro passo dá
        m_ij = 1 + sum_{k != j} p_ik m_kj   =>   (I - P_oo) m_o = 1,
    em que "o" são os estados diferentes de j. Depois,
        m_jj = 1 + sum_{k != j} p_jk m_kj.
    """
    P = np.asarray(P, dtype=float)
    m = P.shape[0]
    M = np.zeros((m, m))
    for j in range(m):
        outros = [k for k in range(m) if k != j]
        A = np.eye(m - 1) - P[np.ix_(outros, outros)]
        M[outros, j] = np.linalg.solve(A, np.ones(m - 1))
        M[j, j] = 1.0 + P[j, outros] @ M[outros, j]
    return M


def matriz_fundamental_Z(P, pi=None) -> np.ndarray:
    """Matriz fundamental da cadeia ergódica: Z = (I - P + 1 pi)^{-1}."""
    P = np.asarray(P, dtype=float)
    pi = pi_sistema_linear(P) if pi is None else np.asarray(pi, dtype=float)
    m = P.shape[0]
    return np.linalg.inv(np.eye(m) - P + np.outer(np.ones(m), pi))


def primeira_passagem_Z(P, pi=None) -> np.ndarray:
    """M pela fórmula matricial: m_ij = (z_jj - z_ij) / pi_j (i != j), m_jj = 1/pi_j."""
    P = np.asarray(P, dtype=float)
    pi = pi_sistema_linear(P) if pi is None else np.asarray(pi, dtype=float)
    Z = matriz_fundamental_Z(P, pi)
    M = (np.diag(Z)[None, :] - Z) / pi[None, :]
    np.fill_diagonal(M, 1.0 / pi)
    return M


def primeira_passagem_empirica(se, niveis, i: int, j: int) -> np.ndarray:
    """Tempos observados de primeira passagem do nível i ao nível j.

    Para cada semana t em que X_t = i, conta os passos até a primeira semana
    s > t com X_s = j, dentro do mesmo segmento. Se o segmento termina antes
    de atingir j, a observação é censurada e descartada (o que tende a
    subestimar a média quando há censura frequente).
    """
    tempos = []
    for seg in segmentos(se, niveis):
        proximo_j = None
        # varre de trás para a frente guardando a próxima ocorrência de j
        for t in range(len(seg) - 1, -1, -1):
            if seg[t] == i and proximo_j is not None:
                tempos.append(proximo_j - t)
            if seg[t] == j:
                proximo_j = t
    return np.array(sorted(tempos), dtype=int)


# ---------------------------------------------------------------------------
# Bloco E – Cadeia absorvente (Etapa 6)
# ---------------------------------------------------------------------------

def absorvente(P, transientes, absorventes) -> dict:
    """Análise da cadeia com estados absorventes (estados = níveis 1..n).

    Com os transientes primeiro, P = [[Q, R], [0, I]] e
        N   = (I - Q)^{-1}         visitas esperadas a cada transiente
        t   = N 1                  tempo médio até a absorção
        var = (2N - I) t - t∘t     variância do tempo até a absorção
        B   = N R                  probabilidades de absorção
    """
    P = np.asarray(P, dtype=float)
    T = [s - 1 for s in transientes]
    A = [s - 1 for s in absorventes]
    Q = P[np.ix_(T, T)]
    R = P[np.ix_(T, A)]
    I = np.eye(len(T))
    N = np.linalg.inv(I - Q)
    t = N @ np.ones(len(T))
    var = (2 * N - I) @ t - t * t
    return {"Q": Q, "R": R, "N": N, "t": t, "var": var, "dp": np.sqrt(var), "B": N @ R}


def neumann(Q, K: int) -> np.ndarray:
    """Soma parcial da série de Neumann: sum_{k=0}^{K} Q^k (laço explícito)."""
    Q = np.asarray(Q, dtype=float)
    termo = np.eye(Q.shape[0])
    soma = termo.copy()
    for _ in range(K):
        termo = termo @ Q
        soma = soma + termo
    return soma


def episodios(se, niveis, de: int = 1, para: int = 2, alvos=(1, 4)) -> np.ndarray:
    """Estado final de cada episódio empírico de absorção.

    Um episódio começa na entrada no nível ``para`` vindo do nível ``de``
    (semanas consecutivas) e termina na primeira visita a um dos ``alvos``.
    Episódios interrompidos por lacuna ou pelo fim da série são censurados e
    descartados. Retorna o array de níveis finais (um por episódio).
    """
    finais = []
    for seg in segmentos(se, niveis):
        for t in range(len(seg) - 1):
            if seg[t] == de and seg[t + 1] == para:
                for s in range(t + 1, len(seg)):
                    if seg[s] in alvos:
                        finais.append(seg[s])
                        break
    return np.array(finais, dtype=int)


def ic_wilson(k: int, n: int, confianca: float = 0.95) -> tuple[float, float]:
    """Intervalo de confiança de Wilson para uma proporção binomial k/n."""
    z = stats.norm.ppf(1 - (1 - confianca) / 2)
    p = k / n
    centro = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    meia = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(centro - meia), float(centro + meia)


# ---------------------------------------------------------------------------
# Bloco F – Previsão e pontuações (Etapa 7)
# ---------------------------------------------------------------------------

def pares_horizonte(se, niveis, h: int):
    """Pares (X_t, X_{t+h}) com as duas semanas registradas e h semanas de distância.

    Retorna (se_origem, x_origem, x_alvo). As semanas intermediárias não
    precisam estar registradas: a previsão e_{X_t} P^h usa só X_t.
    """
    se = np.asarray(se, dtype=int)
    niveis = np.asarray(niveis, dtype=float)
    validos = ~np.isnan(niveis)
    se, niveis = se[validos], niveis[validos].astype(int)
    mapa = {indice_semana(s): (s, x) for s, x in zip(se, niveis)}
    origem, x0, xh = [], [], []
    for i in sorted(mapa):
        if i + h in mapa:
            s, x = mapa[i]
            origem.append(s)
            x0.append(x)
            xh.append(mapa[i + h][1])
    return np.array(origem, dtype=int), np.array(x0, dtype=int), np.array(xh, dtype=int)


def prever(P, estados, h: int) -> np.ndarray:
    """Previsões p_t = e_{X_t} P^h, uma linha por estado de origem."""
    Ph = potencia_quadrados(P, h)
    return Ph[np.asarray(estados, dtype=int) - 1]


def brier(previsoes, observados) -> float:
    """Pontuação de Brier multicategoria: média de ||p_t - e_{X_{t+h}}||_2^2."""
    previsoes = np.asarray(previsoes, dtype=float)
    alvo = np.eye(previsoes.shape[1])[np.asarray(observados, dtype=int) - 1]
    return float(np.mean(np.sum((previsoes - alvo) ** 2, axis=1)))


def log_score(previsoes, observados, piso: float = 1e-6) -> float:
    """Pontuação logarítmica: -média de ln p_t(X_{t+h}), com piso para p = 0."""
    previsoes = np.asarray(previsoes, dtype=float)
    obs = np.asarray(observados, dtype=int) - 1
    p = previsoes[np.arange(len(obs)), obs]
    return float(-np.mean(np.log(np.maximum(p, piso))))


# ---------------------------------------------------------------------------
# Bloco F – Homogeneidade, 2ª ordem e BIC (Etapa 8)
# ---------------------------------------------------------------------------

def estatistica_G2(C_A, C_B) -> dict:
    """Teste de razão de verossimilhança de homogeneidade entre dois períodos.

    G² = 2 sum_s sum_ij n^s_ij ln(p^s_ij / p_ij), com p_ij da matriz agregada
    C_A + C_B; gl = sum_i (c_i - 1), c_i = entradas positivas da linha i da
    matriz agregada (Anderson e Goodman, 1957).
    """
    C_A = np.asarray(C_A, dtype=float)
    C_B = np.asarray(C_B, dtype=float)
    C = C_A + C_B
    with np.errstate(divide="ignore", invalid="ignore"):
        P = C / C.sum(axis=1, keepdims=True)
        G2 = 0.0
        for C_s in (C_A, C_B):
            P_s = C_s / C_s.sum(axis=1, keepdims=True)
            pos = C_s > 0
            G2 += 2.0 * np.sum(C_s[pos] * np.log(P_s[pos] / P[pos]))
    c = (C > 0).sum(axis=1)
    gl = int(np.sum(np.maximum(c - 1, 0)))
    return {"G2": float(G2), "gl": gl, "p_valor": float(stats.chi2.sf(G2, gl)),
            "quantil_95": float(stats.chi2.ppf(0.95, gl))}


def estatistica_G2_contingencia(C_A, C_B) -> float:
    """Segunda implementação de G²: soma, linha a linha, da estatística G de
    tabelas de contingência 2 x m (períodos x destino) via
    scipy.stats.chi2_contingency(lambda_="log-likelihood").

    Linhas em que um dos períodos não tem transições, ou com menos de duas
    colunas positivas, contribuem com zero (p^s_ij = p_ij) e são puladas.
    """
    C_A = np.asarray(C_A, dtype=float)
    C_B = np.asarray(C_B, dtype=float)
    total = 0.0
    for a, b in zip(C_A, C_B):
        cols = (a + b) > 0
        if a.sum() == 0 or b.sum() == 0 or cols.sum() < 2:
            continue
        tabela = np.vstack([a[cols], b[cols]])
        g, *_ = stats.chi2_contingency(tabela, correction=False, lambda_="log-likelihood")
        total += g
    return float(total)


def indice_par(i: int, j: int, m: int = N_ESTADOS) -> int:
    """Índice (0-based) do estado ampliado (X_{t-1}, X_t) = (i, j)."""
    return (i - 1) * m + (j - 1)


def contar_transicoes_2a_ordem(se, niveis, m: int = N_ESTADOS) -> np.ndarray:
    """Contagens 16 x 16 da cadeia de 2ª ordem como cadeia de 1ª ordem.

    Cada tripla consecutiva (a, b, c) dentro de um segmento conta a transição
    do estado ampliado (a, b) para (b, c).
    """
    C2 = np.zeros((m * m, m * m), dtype=int)
    for seg in segmentos(se, niveis):
        for a, b, c in zip(seg, seg[1:], seg[2:]):
            C2[indice_par(a, b, m), indice_par(b, c, m)] += 1
    return C2


def estimar_P_2a_ordem(C2, P1) -> np.ndarray:
    """P de 16 estados por máxima verossimilhança.

    Pares (i, j) nunca observados não têm linha estimável; para que toda
    linha seja estocástica e respeite a estrutura (i, j) -> (j, k), usa-se a
    linha j da cadeia de 1ª ordem P1 como substituta (documentar no relatório).
    """
    C2 = np.asarray(C2, dtype=float)
    P1 = np.asarray(P1, dtype=float)
    m = P1.shape[0]
    P2 = np.zeros_like(C2)
    for i in range(1, m + 1):
        for j in range(1, m + 1):
            r = indice_par(i, j, m)
            n = C2[r].sum()
            for k in range(1, m + 1):
                col = indice_par(j, k, m)
                P2[r, col] = C2[r, col] / n if n > 0 else P1[j - 1, k - 1]
    return P2


def respeita_estrutura_2a_ordem(P2, m: int = N_ESTADOS) -> bool:
    """True se P2[(i,j),(k,l)] = 0 sempre que k != j."""
    P2 = np.asarray(P2)
    for i in range(1, m + 1):
        for j in range(1, m + 1):
            for k in range(1, m + 1):
                if k == j:
                    continue
                for l in range(1, m + 1):
                    if P2[indice_par(i, j, m), indice_par(k, l, m)] != 0:
                        return False
    return True


def colapsar_2a_ordem(C2, m: int = N_ESTADOS) -> np.ndarray:
    """Contagens de 1ª ordem (b -> c) sobre a mesma amostra de triplas.

    Permite comparar as verossimilhanças das ordens 1 e 2 com os mesmos dados.
    """
    C2 = np.asarray(C2)
    C1 = np.zeros((m, m), dtype=C2.dtype)
    for a in range(1, m + 1):
        for b in range(1, m + 1):
            for c in range(1, m + 1):
                C1[b - 1, c - 1] += C2[indice_par(a, b, m), indice_par(b, c, m)]
    return C1


def marginal_2a_ordem(pi16, m: int = N_ESTADOS) -> np.ndarray:
    """Marginal em X_t da distribuição de 16 estados: pi_j = sum_i pi_(i,j)."""
    return np.asarray(pi16, dtype=float).reshape(m, m).sum(axis=0)


def log_verossimilhanca(C, P) -> float:
    """l = sum_ij n_ij ln p_ij (termos com n_ij = 0 não contribuem)."""
    C = np.asarray(C, dtype=float)
    P = np.asarray(P, dtype=float)
    pos = C > 0
    return float(np.sum(C[pos] * np.log(P[pos])))


def parametros_livres(C) -> int:
    """Parâmetros livres: sum_i (c_i - 1) sobre linhas observadas, com c_i o
    número de transições positivas da linha i (zeros estruturais não contam).
    Alternativa conservadora: m(m-1) na 1ª ordem e m²(m-1) na 2ª.
    """
    c = (np.asarray(C) > 0).sum(axis=1)
    return int(np.sum(np.maximum(c - 1, 0)))


def bic(ll: float, k: int, n: int) -> float:
    """BIC = -2 l + k ln n (menor é melhor)."""
    return float(-2.0 * ll + k * np.log(n))
# [/IA]
