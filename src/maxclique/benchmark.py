"""Execucao padronizada dos algoritmos para os experimentos.

Cada execucao gera um dicionario (linha de tabela) com metadados da instancia,
do algoritmo e da solucao. A clique retornada e sempre verificada; uma resposta
invalida interrompe o experimento com ``AssertionError``, pois indicaria erro de
implementacao.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterable

from .exact import EXACT_ALGORITHMS
from .graph import Graph
from .heuristics import HEURISTIC_ALGORITHMS
from .result import CliqueResult

ALGORITHMS: dict[str, Callable[..., CliqueResult]] = {**EXACT_ALGORITHMS, **HEURISTIC_ALGORITHMS}
EXACT = set(EXACT_ALGORITHMS)
HEURISTICS = set(HEURISTIC_ALGORITHMS)


def run(algorithm: str, g: Graph, time_limit: float | None = None, **kwargs) -> CliqueResult:
    """Executa ``algorithm`` em ``g`` e valida a clique produzida."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algoritmo desconhecido: {algorithm}")
    gc.collect()
    gc.disable()
    try:
        result = ALGORITHMS[algorithm](g, time_limit=time_limit, **kwargs)
    finally:
        gc.enable()
    assert g.is_clique(result.clique), f"{algorithm} retornou conjunto que nao e clique em {g.name}"
    return result


def run_row(algorithm: str, g: Graph, time_limit: float | None = None, meta: dict | None = None, **kwargs) -> dict:
    """Executa e devolve uma linha pronta para ``pandas.DataFrame``."""
    r = run(algorithm, g, time_limit=time_limit, **kwargs)
    row = {
        "instance": g.name,
        "n": g.n,
        "m": g.m,
        "density": round(g.density, 4),
        "algorithm": algorithm,
        "type": "exato" if algorithm in EXACT else "heuristica",
        "size": r.size,
        "optimal": r.optimal,
        "timed_out": r.timed_out,
        "time_s": r.time_s,
        "nodes": r.nodes,
    }
    for k, v in r.extra.items():
        if k != "history":
            row[k] = v
    if meta:
        row.update(meta)
    return row


def run_many(
    algorithms: Iterable[str],
    graphs: Iterable[tuple[Graph, dict]],
    time_limit: float | None = None,
    skip: Callable[[str, Graph], bool] | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[dict]:
    """Executa cada algoritmo em cada grafo; ``skip`` permite pular combinacoes inviaveis."""
    rows: list[dict] = []
    algorithms = list(algorithms)
    for g, meta in graphs:
        for alg in algorithms:
            if skip and skip(alg, g):
                continue
            rows.append(run_row(alg, g, time_limit=time_limit, meta=meta))
            if progress:
                last = rows[-1]
                progress(f"{g.name:<32} {alg:<20} size={last['size']:<4} t={last['time_s']:.3f}s")
    return rows
