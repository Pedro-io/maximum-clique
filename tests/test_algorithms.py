"""Testes de corretude. O networkx e usado como oraculo independente para omega(G)."""

from __future__ import annotations

import networkx as nx
import pytest

from maxclique import (
    EXACT,
    HEURISTICS,
    Graph,
    complete_graph,
    erdos_renyi,
    grasp,
    moon_moser,
    planted_clique,
    run,
)
from maxclique.heuristics import _local_search, _ramsey

EXACT_FAST = sorted(EXACT - {"brute_force"})


def omega_nx(g: Graph) -> int:
    return max((len(c) for c in nx.find_cliques(g.to_networkx())), default=0)


SMALL_CASES = [(n, p, s) for n in (1, 5, 12, 16) for p in (0.2, 0.5, 0.8) for s in range(3)]


@pytest.mark.parametrize("n,p,seed", SMALL_CASES)
def test_all_exact_agree_with_oracle_small(n, p, seed):
    g = erdos_renyi(n, p, seed)
    expected = omega_nx(g)
    for alg in EXACT:
        r = run(alg, g)
        assert r.optimal and not r.timed_out
        assert r.size == expected, alg


MEDIUM_CASES = [(40, p, s) for p in (0.3, 0.6, 0.9) for s in range(3)]
MEDIUM_CASES += [(80, p, s) for p in (0.3, 0.6) for s in range(3)]


@pytest.mark.parametrize("n,p,seed", MEDIUM_CASES)
def test_fast_exact_agree_with_oracle_medium(n, p, seed):
    g = erdos_renyi(n, p, seed)
    expected = omega_nx(g)
    for alg in EXACT_FAST:
        assert run(alg, g).size == expected, alg


@pytest.mark.parametrize("n,p,seed", [(n, p, s) for n in (30, 60) for p in (0.1, 0.5, 0.9) for s in range(3)])
def test_heuristics_return_maximal_clique_bounded_by_omega(n, p, seed):
    g = erdos_renyi(n, p, seed)
    omega = omega_nx(g)
    for alg in HEURISTICS:
        r = run(alg, g)
        assert 1 <= r.size <= omega
        if alg in {"greedy", "grasp"}:
            extendable = g.all_mask
            for v in r.clique:
                extendable &= g.adj[v]
            assert extendable == 0, f"{alg} retornou clique nao maximal"


def test_empty_and_trivial_graphs():
    for alg in EXACT | HEURISTICS:
        assert run(alg, Graph(0)).size == 0
        assert run(alg, Graph(1)).size == 1
        assert run(alg, Graph(5)).size == 1


@pytest.mark.parametrize("n", [2, 7, 15])
def test_complete_graph(n):
    g = complete_graph(n)
    for alg in EXACT | HEURISTICS:
        assert run(alg, g).size == n


def test_moon_moser_counts_maximal_cliques():
    g = moon_moser(5)
    r = run("bron_kerbosch", g)
    assert r.size == 5
    assert r.extra["maximal_cliques"] == 3**5


def test_planted_clique_lower_bound():
    g, hidden = planted_clique(150, 0.3, 20, seed=1)
    assert g.is_clique(hidden)
    assert run("mcq", g).size >= 20


def test_timeout_returns_valid_partial_solution():
    g = erdos_renyi(300, 0.9, seed=0)
    for alg in ("bron_kerbosch", "carraghan_pardalos", "brute_force"):
        r = run(alg, g, time_limit=0.2)
        assert r.timed_out and not r.optimal
        assert r.time_s < 2.0


def test_local_search_swap_move():
    # C = {0, 1}; 2 e 3 sao adjacentes entre si e a 0, mas nao a 1: o swap gera {0, 2, 3}.
    g = Graph(4, [(0, 1), (0, 2), (0, 3), (2, 3)])
    result = _local_search(0b0011, g.adj, g.n)
    assert result.bit_count() == 3 and g.is_clique([v for v in range(4) if result >> v & 1])


def test_ramsey_guarantee():
    from math import comb

    for seed in range(5):
        g = erdos_renyi(60, 0.5, seed)
        c, i = _ramsey(g.all_mask, g.adj)
        a, b = c.bit_count(), i.bit_count()
        assert comb(a + b, a) >= g.n
        verts = [v for v in range(g.n) if i >> v & 1]
        assert all(not g.has_edge(u, v) for u in verts for v in verts if u != v)


def test_grasp_reproducible_and_validates_params():
    g = erdos_renyi(100, 0.5, 3)
    assert grasp(g, seed=7).clique == grasp(g, seed=7).clique
    with pytest.raises(ValueError):
        grasp(g, alpha=1.5)


def test_graph_rejects_invalid_edges():
    with pytest.raises(ValueError):
        Graph(3, [(0, 3)])
    with pytest.raises(ValueError):
        Graph(-1)
