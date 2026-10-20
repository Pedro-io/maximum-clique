"""Geradores de instancias para os experimentos.

Todos os geradores sao deterministicos dada a semente, garantindo
reprodutibilidade dos experimentos.
"""

from __future__ import annotations

import random

from .graph import Graph


def erdos_renyi(n: int, p: float, seed: int | None = None) -> Graph:
    """Grafo aleatorio G(n, p): cada uma das n(n-1)/2 arestas existe com probabilidade p.

    Para G(n, 1/2), a clique maxima tem tamanho aproximadamente 2 log2(n) com
    alta probabilidade (Matula, 1976; Grimmett e McDiarmid, 1975), o que permite
    validar empiricamente os resultados.

    Referencia:
        ERDOS, P.; RENYI, A. On random graphs I. Publicationes Mathematicae
        Debrecen, v. 6, p. 290-297, 1959.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("p deve estar em [0, 1]")
    rng = random.Random(seed)
    g = Graph(n, name=f"G({n},{p})#s{seed}")
    adj = g.adj
    for u in range(n):
        mask = 0
        for v in range(u + 1, n):
            if rng.random() < p:
                mask |= 1 << v
                adj[v] |= 1 << u
        adj[u] |= mask
    return g


def planted_clique(n: int, p: float, k: int, seed: int | None = None) -> tuple[Graph, list[int]]:
    """G(n, p) com uma clique de tamanho k inserida em vertices sorteados.

    Garante omega(G) >= k. Quando k e bem maior que a clique natural de G(n, p)
    (cerca de 2 log_{1/p} n), a clique plantada e a maxima com alta
    probabilidade. Instancias com k proximo de sqrt(n) sao classicamente
    dificeis para heuristicas polinomiais.

    Referencias:
        KUCERA, L. Expected complexity of graph partitioning problems. Discrete
        Applied Mathematics, v. 57, n. 2-3, p. 193-212, 1995.

        ALON, N.; KRIVELEVICH, M.; SUDAKOV, B. Finding a large hidden clique in
        a random graph. Random Structures & Algorithms, v. 13, n. 3-4,
        p. 457-466, 1998.
    """
    if not 0 <= k <= n:
        raise ValueError("k deve estar em [0, n]")
    g = erdos_renyi(n, p, seed)
    rng = random.Random(None if seed is None else seed + 1_000_003)
    hidden = sorted(rng.sample(range(n), k))
    for i, u in enumerate(hidden):
        for v in hidden[i + 1:]:
            g.add_edge(u, v)
    g.name = f"planted({n},{p},k={k})#s{seed}"
    return g, hidden


def complete_graph(n: int) -> Graph:
    g = Graph(n, name=f"K{n}")
    full = g.all_mask
    g.adj = [full & ~(1 << v) for v in range(n)]
    return g


def moon_moser(k: int) -> Graph:
    """Grafo de Moon-Moser: complemento de k triangulos disjuntos (n = 3k).

    Possui 3^k = 3^(n/3) cliques maximais, o maximo possivel, sendo o pior caso
    da enumeracao de Bron-Kerbosch. Sua clique maxima tem tamanho k.

    Referencia:
        MOON, J. W.; MOSER, L. On cliques in graphs. Israel Journal of
        Mathematics, v. 3, p. 23-28, 1965.
    """
    n = 3 * k
    g = Graph(n, name=f"moon_moser({k})")
    for u in range(n):
        for v in range(u + 1, n):
            if u // 3 != v // 3:
                g.add_edge(u, v)
    return g
