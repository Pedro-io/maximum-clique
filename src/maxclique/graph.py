"""Representacao de grafos simples nao direcionados por listas de adjacencia em bitset.

Cada vertice ``v`` possui uma mascara inteira ``adj[v]`` cujo bit ``u`` vale 1
se e somente se a aresta {u, v} existe. Operacoes de conjunto (intersecao,
diferenca, cardinalidade) passam a custar O(n / w) palavras de maquina, o que
torna algoritmos de busca exaustiva viaveis em Python para centenas de
vertices.

Referencia da tecnica:
    SAN SEGUNDO, P.; RODRIGUEZ-LOSADA, D.; JIMENEZ, A. An exact bit-parallel
    algorithm for the maximum clique problem. Computers & Operations Research,
    v. 38, n. 2, p. 571-581, 2011. doi:10.1016/j.cor.2010.07.019
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence

MAX_VERTICES = 100_000
"""Limite defensivo para evitar consumo excessivo de memoria com entradas invalidas."""


def iter_bits(mask: int) -> Iterator[int]:
    """Itera sobre os indices dos bits ligados de ``mask`` em ordem crescente."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def lowest_bit(mask: int) -> int:
    """Indice do bit menos significativo ligado (``mask`` deve ser nao nulo)."""
    return (mask & -mask).bit_length() - 1


def mask_of(vertices: Iterable[int]) -> int:
    """Converte uma colecao de indices de vertices em mascara de bits."""
    mask = 0
    for v in vertices:
        mask |= 1 << v
    return mask


class Graph:
    """Grafo simples nao direcionado com vertices ``0..n-1``.

    Lacos e arestas repetidas sao ignorados. Vertices fora do intervalo geram
    ``ValueError``, o que protege os algoritmos de entradas malformadas.
    """

    __slots__ = ("n", "adj", "name", "_m")

    def __init__(self, n: int, edges: Iterable[tuple[int, int]] = (), name: str = "") -> None:
        if not isinstance(n, int) or n < 0:
            raise ValueError("numero de vertices deve ser inteiro nao negativo")
        if n > MAX_VERTICES:
            raise ValueError(f"numero de vertices excede o limite de {MAX_VERTICES}")
        self.n = n
        self.adj: list[int] = [0] * n
        self.name = name
        for u, v in edges:
            self.add_edge(u, v)
        self._m: int | None = None

    def add_edge(self, u: int, v: int) -> None:
        if not (0 <= u < self.n and 0 <= v < self.n):
            raise ValueError(f"aresta ({u}, {v}) fora do intervalo [0, {self.n})")
        if u == v:
            return
        self.adj[u] |= 1 << v
        self.adj[v] |= 1 << u
        self._m = None

    @property
    def all_mask(self) -> int:
        return (1 << self.n) - 1

    def has_edge(self, u: int, v: int) -> bool:
        return bool(self.adj[u] >> v & 1)

    def neighbors(self, v: int) -> list[int]:
        return list(iter_bits(self.adj[v]))

    def degree(self, v: int) -> int:
        return self.adj[v].bit_count()

    def degrees(self) -> list[int]:
        return [a.bit_count() for a in self.adj]

    @property
    def m(self) -> int:
        if self._m is None:
            self._m = sum(self.degrees()) // 2
        return self._m

    @property
    def density(self) -> float:
        if self.n < 2:
            return 0.0
        return 2 * self.m / (self.n * (self.n - 1))

    def edges(self) -> Iterator[tuple[int, int]]:
        for u in range(self.n):
            for v in iter_bits(self.adj[u] >> (u + 1)):
                yield u, u + 1 + v

    def is_clique(self, vertices: Sequence[int]) -> bool:
        """Verifica em O(k) operacoes de bitset se ``vertices`` forma uma clique."""
        if len(set(vertices)) != len(vertices):
            return False
        if any(not 0 <= v < self.n for v in vertices):
            return False
        mask = mask_of(vertices)
        return all((mask & ~(1 << v)) & ~self.adj[v] == 0 for v in vertices)

    def complement(self) -> Graph:
        g = Graph(self.n, name=f"complement({self.name})")
        full = self.all_mask
        g.adj = [(full & ~a) & ~(1 << v) for v, a in enumerate(self.adj)]
        return g

    def subgraph_relabel(self, order: Sequence[int]) -> Graph:
        """Retorna copia com o vertice ``order[i]`` renomeado para ``i``."""
        pos = {v: i for i, v in enumerate(order)}
        if len(pos) != self.n:
            raise ValueError("order deve ser uma permutacao de todos os vertices")
        g = Graph(self.n, name=self.name)
        new_adj = [0] * self.n
        for v in range(self.n):
            mask = 0
            for u in iter_bits(self.adj[v]):
                mask |= 1 << pos[u]
            new_adj[pos[v]] = mask
        g.adj = new_adj
        return g

    def to_networkx(self):
        import networkx as nx

        h = nx.Graph()
        h.add_nodes_from(range(self.n))
        h.add_edges_from(self.edges())
        return h

    @classmethod
    def from_networkx(cls, h, name: str = "") -> Graph:
        nodes = list(h.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        return cls(len(nodes), ((idx[u], idx[v]) for u, v in h.edges()), name=name)

    def __repr__(self) -> str:
        label = f" {self.name!r}" if self.name else ""
        return f"<Graph{label} n={self.n} m={self.m} density={self.density:.3f}>"
