"""Heuristicas e algoritmo de aproximacao para o Problema da Clique Maxima.

* :func:`greedy`: construtiva gulosa pelo grau residual, O(omega * n) operacoes de
  bitset (O(omega * n^2 / w) operacoes de palavra; O(n^3 / w) no pior caso).
* :func:`grasp`: GRASP (construcao gulosa aleatorizada + busca local (1,2)-swap).
* :func:`clique_removal`: algoritmo de aproximacao de Boppana e Halldorsson com
  razao garantida O(n / (log n)^2).

Contexto teorico: a Clique Maxima nao admite aproximacao com razao n^(1-eps)
para nenhum eps > 0, a menos que P = NP (Hastad, 1999; Zuckerman, 2007). Assim,
nenhuma heuristica polinomial tem garantia de qualidade proxima do otimo, o que
motiva a comparacao empirica realizada nos experimentos.
"""

from __future__ import annotations

import random
import sys

from .graph import Graph, iter_bits, lowest_bit
from .result import CliqueResult, Deadline

if sys.getrecursionlimit() < 10_000:
    sys.setrecursionlimit(10_000)


def _max_residual_degree(p: int, adj: list[int]) -> int:
    """Vertice de ``p`` com mais vizinhos dentro de ``p`` (desempate pelo menor indice)."""
    best_v, best_d = -1, -1
    for v in iter_bits(p):
        d = (p & adj[v]).bit_count()
        if d > best_d:
            best_v, best_d = v, d
    return best_v


def greedy(g: Graph, time_limit: float | None = None) -> CliqueResult:
    """Heuristica construtiva gulosa pelo grau no subgrafo residual.

    Parte de C vazio e P = V. Enquanto houver candidatos, adiciona a C o vertice
    de P com maior numero de vizinhos em P e restringe P a sua vizinhanca. O
    resultado e sempre uma clique maximal (nao extensivel), mas nao
    necessariamente maxima.

    E o analogo, no grafo complementar, da heuristica de grau minimo para
    Conjunto Independente analisada por Johnson.

    Complexidade: O(omega * n) operacoes de bitset, equivalentes a O(omega * n^2 / w)
    operacoes de palavra de maquina de w bits (no pior caso omega = n, O(n^3 / w)).

    Referencias:
        JOHNSON, D. S. Approximation algorithms for combinatorial problems.
        Journal of Computer and System Sciences, v. 9, n. 3, p. 256-278, 1974.
        doi:10.1016/S0022-0000(74)80044-9

        PARDALOS, P. M.; XUE, J. The maximum clique problem. Journal of Global
        Optimization, v. 4, n. 3, p. 301-328, 1994. doi:10.1007/BF01098364
    """
    deadline = Deadline(time_limit)
    adj = g.adj
    clique: list[int] = []
    p = g.all_mask
    while p:
        v = _max_residual_degree(p, adj)
        clique.append(v)
        p &= adj[v]
    return CliqueResult(
        algorithm="greedy",
        clique=sorted(clique),
        optimal=False,
        timed_out=False,
        time_s=deadline.elapsed(),
        nodes=len(clique),
    )


def _randomized_construction(adj: list[int], all_mask: int, alpha: float, rng: random.Random) -> int:
    """Fase construtiva do GRASP com lista restrita de candidatos (RCL) por valor.

    A cada passo, os candidatos com grau residual em
    [d_max - alpha * (d_max - d_min), d_max] formam a RCL, da qual um vertice e
    sorteado uniformemente. alpha = 0 reproduz o guloso puro; alpha = 1 e
    totalmente aleatorio.
    """
    clique = 0
    p = all_mask
    while p:
        verts = list(iter_bits(p))
        degs = [(p & adj[v]).bit_count() for v in verts]
        d_max, d_min = max(degs), min(degs)
        threshold = d_max - alpha * (d_max - d_min)
        rcl = [v for v, d in zip(verts, degs) if d >= threshold]
        v = rng.choice(rcl)
        clique |= 1 << v
        p &= adj[v]
    return clique


def _local_search(clique: int, adj: list[int], n: int) -> int:
    """Busca local por movimentos de adicao e (1,2)-swap.

    Para cada vertice u fora de C, calcula-se o conjunto de vertices de C que
    nao sao adjacentes a u. Se esse conjunto e vazio, u e adicionado a C
    (movimento ADD). Se contem exatamente um vertice v, u e "1-tight" em relacao
    a v. Quando dois vertices 1-tight em relacao ao mesmo v sao adjacentes entre
    si, trocar v por ambos aumenta a clique em uma unidade ((1,2)-swap). Repete
    ate atingir um otimo local.

    E a adaptacao para cliques (via grafo complementar) da busca local de
    Andrade, Resende e Werneck para Conjunto Independente Maximo.
    """
    improved = True
    while improved:
        improved = False
        tight: dict[int, int] = {}
        outside = ((1 << n) - 1) & ~clique
        for u in iter_bits(outside):
            missing = clique & ~adj[u]
            if missing == 0:
                clique |= 1 << u
                improved = True
                break
            if missing & (missing - 1) == 0:
                v = lowest_bit(missing)
                tight[v] = tight.get(v, 0) | (1 << u)
        if improved:
            continue
        for v, cand in tight.items():
            for u in iter_bits(cand):
                partners = cand & adj[u]
                if partners:
                    w = lowest_bit(partners)
                    clique = (clique & ~(1 << v)) | (1 << u) | (1 << w)
                    improved = True
                    break
            if improved:
                break
    return clique


def grasp(
    g: Graph,
    time_limit: float | None = None,
    iterations: int = 100,
    alpha: float = 0.2,
    seed: int | None = 0,
    local_search: bool = True,
) -> CliqueResult:
    """GRASP (Greedy Randomized Adaptive Search Procedure) para Clique Maxima.

    Cada iteracao constroi uma clique maximal com a construcao gulosa
    aleatorizada (:func:`_randomized_construction`) e a melhora com a busca local
    (:func:`_local_search`). A melhor clique de todas as iteracoes e retornada.
    O historico da melhor solucao por iteracao fica em ``extra["history"]``
    para analise de convergencia.

    Parametros:
        iterations: numero maximo de iteracoes (para antes se o tempo acabar).
        alpha: parametro de aleatoriedade da RCL, em [0, 1].
        seed: semente do gerador pseudoaleatorio (reprodutibilidade).
        local_search: desativa a busca local quando False (estudo de ablacao).

    Complexidade por iteracao: O(omega * n^2 / w) na construcao e O(n^2 / w) por
    passada da busca local (calculo dos vertices ausentes em bitsets de n bits para
    os n - |C| vertices externos e varredura dos ate n candidatos 1-tight no movimento
    (1,2)-swap), totalizando O(omega * n^2 / w) no pior caso de ate omega melhorias
    sucessivas na busca local.

    Referencias:
        FEO, T. A.; RESENDE, M. G. C.; SMITH, S. H. A greedy randomized adaptive
        search procedure for maximum independent set. Operations Research,
        v. 42, n. 5, p. 860-878, 1994. doi:10.1287/opre.42.5.860

        FEO, T. A.; RESENDE, M. G. C. Greedy randomized adaptive search
        procedures. Journal of Global Optimization, v. 6, p. 109-133, 1995.
        doi:10.1007/BF01096763

        ANDRADE, D. V.; RESENDE, M. G. C.; WERNECK, R. F. Fast local search for
        the maximum independent set problem. Journal of Heuristics, v. 18, n. 4,
        p. 525-547, 2012. doi:10.1007/s10732-012-9196-4
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha deve estar em [0, 1]")
    if iterations < 1:
        raise ValueError("iterations deve ser >= 1")
    deadline = Deadline(time_limit, check_every=1)
    rng = random.Random(seed)
    adj, n = g.adj, g.n
    best = 0
    history: list[int] = []
    done = 0
    timed_out = False
    if n:
        for _ in range(iterations):
            if deadline.expired():
                timed_out = True
                break
            clique = _randomized_construction(adj, g.all_mask, alpha, rng)
            if local_search:
                clique = _local_search(clique, adj, n)
            if clique.bit_count() > best.bit_count():
                best = clique
            done += 1
            history.append(best.bit_count())
    return CliqueResult(
        algorithm="grasp" if local_search else "grasp_no_ls",
        clique=list(iter_bits(best)),
        optimal=False,
        timed_out=timed_out,
        time_s=deadline.elapsed(),
        nodes=done,
        extra={"history": history, "alpha": alpha, "seed": seed},
    )


def _ramsey(p: int, adj: list[int]) -> tuple[int, int]:
    """Procedimento RAMSEY: retorna (clique, conjunto independente) em ``p``.

    Escolhe um vertice v, resolve recursivamente N(v) e o seu complemento em p,
    e combina: a clique pode receber v pelo lado dos vizinhos e o conjunto
    independente pelo lado dos nao vizinhos. Garante |C| e |I| tais que
    binom(|C| + |I|, |C|) >= |p| (teorema de Ramsey constructivo).
    """
    if p == 0:
        return 0, 0
    v = lowest_bit(p)
    bit = 1 << v
    rest = p & ~bit
    c1, i1 = _ramsey(rest & adj[v], adj)
    c2, i2 = _ramsey(rest & ~adj[v], adj)
    c1 |= bit
    i2 |= bit
    clique = c1 if c1.bit_count() >= c2.bit_count() else c2
    indep = i1 if i1.bit_count() >= i2.bit_count() else i2
    return clique, indep


def clique_removal(g: Graph, time_limit: float | None = None) -> CliqueResult:
    """Algoritmo de aproximacao CLIQUE-REMOVAL de Boppana e Halldorsson.

    Executa RAMSEY repetidamente: a cada rodada guarda a clique obtida e remove
    do grafo o conjunto independente obtido, ate o grafo ficar vazio. Retorna a
    maior clique encontrada.

    Garantia: razao de aproximacao O(n / (log n)^2), a melhor conhecida para
    algoritmos deste tipo na epoca e proxima do limite de inaproximabilidade.
    Deterministico e polinomial: O(n) rodadas, cada uma com O(n) chamadas recursivas
    de custo O(n / w), totalizando O(n^3 / w) operacoes de palavra no pior caso.

    Referencia:
        BOPPANA, R.; HALLDORSSON, M. M. Approximating maximum independent sets
        by excluding subgraphs. BIT Numerical Mathematics, v. 32, n. 2,
        p. 180-196, 1992. doi:10.1007/BF01994876
    """
    deadline = Deadline(time_limit)
    adj = g.adj
    p = g.all_mask
    best = 0
    rounds = 0
    timed_out = False
    while p:
        if deadline.expired():
            timed_out = True
            break
        clique, indep = _ramsey(p, adj)
        rounds += 1
        if clique.bit_count() > best.bit_count():
            best = clique
        p &= ~indep
    return CliqueResult(
        algorithm="clique_removal",
        clique=list(iter_bits(best)),
        optimal=False,
        timed_out=timed_out,
        time_s=deadline.elapsed(),
        nodes=rounds,
        extra={"rounds": rounds},
    )


HEURISTIC_ALGORITHMS = {
    "greedy": greedy,
    "grasp": grasp,
    "clique_removal": clique_removal,
}
