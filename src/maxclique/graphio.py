"""Leitura e escrita de grafos nos formatos DIMACS (.clq) e Matrix Market (.mtx).

Formato DIMACS (Second DIMACS Implementation Challenge, 1993):
    c comentario
    p edge <n> <m>
    e <u> <v>        (vertices indexados a partir de 1)

Formato Matrix Market coordenado, usado pelo Network Repository:
    %%MatrixMarket matrix coordinate pattern symmetric
    <n> <n> <m>
    <u> <v>          (indexado a partir de 1)

Os leitores validam cabecalho, indices e tamanho do arquivo, rejeitando
entradas malformadas com ``ValueError`` em vez de propagar excecoes internas.

Referencia:
    JOHNSON, D. S.; TRICK, M. A. (Eds.). Cliques, Coloring, and Satisfiability:
    Second DIMACS Implementation Challenge. DIMACS Series in Discrete
    Mathematics and Theoretical Computer Science, v. 26. AMS, 1996.
"""

from __future__ import annotations

from pathlib import Path

from .graph import Graph

MAX_FILE_BYTES = 64 * 1024 * 1024


def _read_text(path: str | Path) -> tuple[Path, list[str]]:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"arquivo nao encontrado: {path.name}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"arquivo excede {MAX_FILE_BYTES} bytes: {path.name}")
    return path, path.read_text(encoding="ascii", errors="strict").splitlines()


def _parse_vertex(token: str, n: int, lineno: int) -> int:
    if not token.isdigit():
        raise ValueError(f"linha {lineno}: indice de vertice invalido")
    v = int(token)
    if not 1 <= v <= n:
        raise ValueError(f"linha {lineno}: vertice {v} fora de [1, {n}]")
    return v - 1


def read_dimacs(path: str | Path) -> Graph:
    path, lines = _read_text(path)
    g: Graph | None = None
    for lineno, raw in enumerate(lines, 1):
        parts = raw.split()
        if not parts or parts[0] == "c":
            continue
        if parts[0] == "p":
            if g is not None or len(parts) != 4 or not parts[2].isdigit():
                raise ValueError(f"linha {lineno}: cabecalho 'p' invalido")
            g = Graph(int(parts[2]), name=path.stem)
        elif parts[0] == "e":
            if g is None:
                raise ValueError(f"linha {lineno}: aresta antes do cabecalho")
            if len(parts) != 3:
                raise ValueError(f"linha {lineno}: aresta malformada")
            g.add_edge(_parse_vertex(parts[1], g.n, lineno), _parse_vertex(parts[2], g.n, lineno))
        else:
            raise ValueError(f"linha {lineno}: tipo de linha desconhecido")
    if g is None:
        raise ValueError("cabecalho 'p' ausente")
    return g


def read_mtx(path: str | Path) -> Graph:
    path, lines = _read_text(path)
    g: Graph | None = None
    for lineno, raw in enumerate(lines, 1):
        parts = raw.split()
        if not parts or parts[0].startswith("%"):
            continue
        if g is None:
            # Formato padrao "n n m"; alguns arquivos do repositorio trazem apenas "n".
            if not 1 <= len(parts) <= 3 or not all(t.isdigit() for t in parts):
                raise ValueError(f"linha {lineno}: dimensao invalida")
            if len(parts) >= 2 and parts[0] != parts[1]:
                raise ValueError(f"linha {lineno}: matriz de adjacencia deve ser quadrada")
            g = Graph(int(parts[0]), name=path.stem)
            continue
        if len(parts) < 2:
            raise ValueError(f"linha {lineno}: aresta malformada")
        g.add_edge(_parse_vertex(parts[0], g.n, lineno), _parse_vertex(parts[1], g.n, lineno))
    if g is None:
        raise ValueError("linha de dimensao ausente")
    return g


def read_graph(path: str | Path) -> Graph:
    suffix = Path(path).suffix.lower()
    if suffix in {".clq", ".col", ".dimacs"}:
        return read_dimacs(path)
    if suffix == ".mtx":
        return read_mtx(path)
    raise ValueError(f"extensao nao suportada: {suffix}")


def write_dimacs(g: Graph, path: str | Path, comments: list[str] | None = None) -> None:
    lines = [f"c {c}" for c in (comments or [])]
    lines.append(f"p edge {g.n} {g.m}")
    lines.extend(f"e {u + 1} {v + 1}" for u, v in g.edges())
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")
