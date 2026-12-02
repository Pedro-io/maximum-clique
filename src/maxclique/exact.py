"""Algoritmos exatos para o Problema da Clique Maxima.

Todos os algoritmos recebem um :class:`~maxclique.graph.Graph`, aceitam um limite
de tempo opcional e retornam :class:`~maxclique.result.CliqueResult`. Quando o
limite e atingido, a melhor clique encontrada ate o momento e devolvida com
``optimal=False`` e ``timed_out=True``.

Implementados:

* :func:`brute_force`: enumeracao exaustiva de subconjuntos, O(2^n * n) operacoes
  de bitset (O(2^n * n^2 / w) operacoes de palavra) no pior caso.
* :func:`bron_kerbosch`: enumeracao de cliques maximais com pivoteamento de
  Tomita, O(3^(n/3)) no pior caso.
* :func:`carraghan_pardalos`: branch and bound com limitante |C| + |P|.
* :func:`mcq`: branch and bound com limitante por coloracao gulosa (MCQ), em
  versao bit-paralela.
"""

from __future__ import annotations

import sys
from itertools import combinations

from .graph import Graph, iter_bits, lowest_bit
from .result import CliqueResult, Deadline, SearchTimeout

# A profundidade da recursao e limitada pelo tamanho da clique maxima + 1, mas
# grafos densos com centenas de vertices podem ultrapassar o limite padrao (1000).
if sys.getrecursionlimit() < 10_000:
    sys.setrecursionlimit(10_000)


def _finish(name, best, deadline, timed_out, nodes, extra=None) -> CliqueResult:
    return CliqueResult(
        algorithm=name,
        clique=sorted(best),
        optimal=not timed_out,
        timed_out=timed_out,
        time_s=deadline.elapsed(),
        nodes=nodes,
        extra=extra or {},
    )


def brute_force(g: Graph, time_limit: float | None = None) -> CliqueResult:
    """Busca exaustiva sobre todos os subconjuntos de vertices.

    Testa os subconjuntos em ordem decrescente de cardinalidade k = n, n-1, ..., 1;
    o primeiro subconjunto que forma clique e, portanto, maximo. Corresponde a
    aplicacao direta da definicao do problema e serve como linha de base e
    oraculo de corretude para instancias pequenas.

    Complexidade: melhor caso Omega(n^2 / w) (grafo completo K_n, em que o primeiro
    subconjunto testado k = n ja forma clique e encerra a busca); pior caso O(2^n * n)
    operacoes de bitset, equivalentes a O(2^n * n^2 / w) operacoes de palavra de
    maquina de w bits (grafos vazios ou esparsos com omega constante, nos quais quase
    todos os 2^n subconjuntos precisam ser inspecionados).

    Referencia:
        GAREY, M. R.; JOHNSON, D. S. Computers and Intractability: A Guide to the
        Theory of NP-Completeness. W. H. Freeman, 1979. (Problema GT19, CLIQUE.)
    """
    deadline = Deadline(time_limit, check_every=1024)
    best: list[int] = []
    adj = g.adj
    try:
        for k in range(g.n, 0, -1):
            for subset in combinations(range(g.n), k):
                deadline.tick()
                mask = 0
                for v in subset:
                    mask |= 1 << v
                if all((mask ^ (1 << v)) & ~adj[v] == 0 for v in subset):
                    best = list(subset)
                    return _finish("brute_force", best, deadline, False, deadline.ticks)
        return _finish("brute_force", best, deadline, False, deadline.ticks)
    except SearchTimeout:
        return _finish("brute_force", best, deadline, True, deadline.ticks)


def bron_kerbosch(g: Graph, time_limit: float | None = None) -> CliqueResult:
    """Bron-Kerbosch com pivoteamento (variante de Tomita, Tanaka e Takahashi).

    Enumera todas as cliques maximais mantendo tres conjuntos: R (clique atual),
    P (candidatos) e X (vertices ja processados). O pivo u e escolhido em P U X
    maximizando |P intersecao N(u)|, e apenas os vertices de P fora de N(u) sao
    ramificados. A maior clique maximal enumerada e a clique maxima.

    Nao ha poda por limitante superior: o algoritmo resolve um problema mais
    geral (enumeracao), o que o torna uma referencia classica para comparar com
    os metodos de branch and bound.

    Complexidade: O(3^(n/3)) no pior caso, otimo em funcao do numero maximo de
    cliques maximais de um grafo (Moon e Moser, 1965).

    Referencias:
        BRON, C.; KERBOSCH, J. Algorithm 457: finding all cliques of an undirected
        graph. Communications of the ACM, v. 16, n. 9, p. 575-577, 1973.
        doi:10.1145/362342.362367

        TOMITA, E.; TANAKA, A.; TAKAHASHI, H. The worst-case time complexity for
        generating all maximal cliques and computational experiments. Theoretical
        Computer Science, v. 363, n. 1, p. 28-42, 2006. doi:10.1016/j.tcs.2006.06.015
    """
    deadline = Deadline(time_limit)
    adj = g.adj
    best: list[int] = []
    r: list[int] = []
    maximal_count = 0

    def expand(p: int, x: int) -> None:
        nonlocal best, maximal_count
        deadline.tick()
        if p == 0:
            if x == 0:
                maximal_count += 1
                if len(r) > len(best):
                    best = r.copy()
            return
        pivot_mask = 0
        pivot_score = -1
        for u in iter_bits(p | x):
            score = (p & adj[u]).bit_count()
            if score > pivot_score:
                pivot_score = score
                pivot_mask = adj[u]
        for v in iter_bits(p & ~pivot_mask):
            r.append(v)
            expand(p & adj[v], x & adj[v])
            r.pop()
            bit = 1 << v
            p &= ~bit
            x |= bit

    try:
        if g.n:
            expand(g.all_mask, 0)
        timed_out = False
    except SearchTimeout:
        timed_out = True
    return _finish(
        "bron_kerbosch", best, deadline, timed_out, deadline.ticks,
        {"maximal_cliques": maximal_count},
    )


def carraghan_pardalos(g: Graph, time_limit: float | None = None) -> CliqueResult:
    """Branch and bound de Carraghan e Pardalos.

    Os vertices sao ordenados por grau nao decrescente. Cada no da busca possui
    uma clique corrente C e um conjunto de candidatos P (vertices adjacentes a
    todos de C e posteriores na ordem). Um ramo e podado quando
    |C| + |P| <= |melhor clique|, pois nenhuma extensao pode superar a
    incumbente.

    Complexidade: exponencial no pior caso; a poda simples |C| + |P| e eficaz em
    grafos esparsos (onde a ordenacao por menor grau reduz o tamanho inicial de P),
    mas degrada em grafos densos ou estruturados com cliques grandes (ex.: c-fat200-5),
    nos quais demora a obter uma incumbente forte.

    Referencia:
        CARRAGHAN, R.; PARDALOS, P. M. An exact algorithm for the maximum clique
        problem. Operations Research Letters, v. 9, n. 6, p. 375-382, 1990.
        doi:10.1016/0167-6377(90)90057-C
    """
    deadline = Deadline(time_limit)
    order = sorted(range(g.n), key=g.degree)
    h = g.subgraph_relabel(order)
    adj = h.adj
    best: list[int] = []
    c: list[int] = []

    def expand(p: int) -> None:
        nonlocal best
        deadline.tick()
        if p == 0:
            if len(c) > len(best):
                best = c.copy()
            return
        while p:
            if len(c) + p.bit_count() <= len(best):
                return
            v = lowest_bit(p)
            p &= ~(1 << v)
            c.append(v)
            expand(p & adj[v])
            c.pop()

    try:
        if g.n:
            expand(h.all_mask)
        timed_out = False
    except SearchTimeout:
        timed_out = True
    best = [order[v] for v in best]
    return _finish("carraghan_pardalos", best, deadline, timed_out, deadline.ticks)


def _color_sort(p: int, adj: list[int]) -> tuple[list[int], list[int]]:
    """Coloracao gulosa sequencial dos vertices de ``p`` (procedimento NUMBER-SORT).

    Retorna os vertices ordenados por classe de cor nao decrescente e a cor de
    cada um. Vertices com a mesma cor formam um conjunto independente; logo,
    qualquer clique em ``p`` tem no maximo ``max(cor)`` vertices, e a clique
    contida entre os ``i`` primeiros vertices tem no maximo ``cor[i]`` vertices.
    """
    order: list[int] = []
    colors: list[int] = []
    uncolored = p
    color = 0
    while uncolored:
        color += 1
        q = uncolored
        while q:
            v = lowest_bit(q)
            bit = 1 << v
            q &= ~adj[v] & ~bit
            uncolored &= ~bit
            order.append(v)
            colors.append(color)
    return order, colors


def mcq(g: Graph, time_limit: float | None = None) -> CliqueResult:
    """Algoritmo MCQ de Tomita e Seki em versao bit-paralela.

    Branch and bound em que o limitante superior de cada no e o numero de cores
    de uma coloracao gulosa dos candidatos, bem mais justo que |P|. Os vertices
    sao inicialmente ordenados por grau nao crescente; em cada no, os candidatos
    sao expandidos da maior para a menor cor, e o laco termina assim que
    |C| + cor(v) <= |melhor clique|.

    Os conjuntos sao representados como bitsets, como no algoritmo BBMC de San
    Segundo et al., reduzindo o custo de intersecoes e da coloracao.

    Complexidade: exponencial no pior caso; na pratica e ordens de grandeza
    mais rapido que Carraghan-Pardalos em grafos densos.

    Referencias:
        TOMITA, E.; SEKI, T. An efficient branch-and-bound algorithm for finding
        a maximum clique. In: Discrete Mathematics and Theoretical Computer
        Science (DMTCS 2003). LNCS 2731, Springer, 2003, p. 278-289.
        doi:10.1007/3-540-45066-1_22

        SAN SEGUNDO, P.; RODRIGUEZ-LOSADA, D.; JIMENEZ, A. An exact bit-parallel
        algorithm for the maximum clique problem. Computers & Operations
        Research, v. 38, n. 2, p. 571-581, 2011. doi:10.1016/j.cor.2010.07.019
    """
    deadline = Deadline(time_limit)
    order = sorted(range(g.n), key=g.degree, reverse=True)
    h = g.subgraph_relabel(order)
    adj = h.adj
    best: list[int] = []
    c: list[int] = []

    def expand(p: int) -> None:
        nonlocal best
        deadline.tick()
        vertices, colors = _color_sort(p, adj)
        for i in range(len(vertices) - 1, -1, -1):
            if len(c) + colors[i] <= len(best):
                return
            v = vertices[i]
            c.append(v)
            new_p = p & adj[v]
            if new_p:
                expand(new_p)
            elif len(c) > len(best):
                best = c.copy()
            c.pop()
            p &= ~(1 << v)

    try:
        if g.n:
            expand(h.all_mask)
        timed_out = False
    except SearchTimeout:
        timed_out = True
    best = [order[v] for v in best]
    return _finish("mcq", best, deadline, timed_out, deadline.ticks)


EXACT_ALGORITHMS = {
    "brute_force": brute_force,
    "bron_kerbosch": bron_kerbosch,
    "carraghan_pardalos": carraghan_pardalos,
    "mcq": mcq,
}
