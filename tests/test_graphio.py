from __future__ import annotations

import pytest

from maxclique import erdos_renyi, read_dimacs, read_mtx, write_dimacs


def test_dimacs_roundtrip(tmp_path):
    g = erdos_renyi(30, 0.4, seed=2)
    path = tmp_path / "g.clq"
    write_dimacs(g, path, comments=["teste"])
    h = read_dimacs(path)
    assert h.n == g.n and h.adj == g.adj


@pytest.mark.parametrize(
    "content",
    [
        "e 1 2\n",                    # aresta antes do cabecalho
        "p edge 3 1\ne 1 4\n",        # vertice fora do intervalo
        "p edge 3 1\ne 1 -2\n",       # indice negativo
        "p edge x 1\n",               # cabecalho invalido
        "p edge 3 1\nz 1 2\n",        # tipo de linha desconhecido
        "c apenas comentario\n",      # sem cabecalho
    ],
)
def test_dimacs_rejects_malformed(tmp_path, content):
    path = tmp_path / "bad.clq"
    path.write_text(content)
    with pytest.raises(ValueError):
        read_dimacs(path)


def test_mtx_reader(tmp_path):
    path = tmp_path / "g.mtx"
    path.write_text("%%MatrixMarket matrix coordinate pattern symmetric\n3 3 2\n2 1\n3 2\n")
    g = read_mtx(path)
    assert g.n == 3 and g.m == 2 and g.has_edge(0, 1) and g.has_edge(1, 2)
