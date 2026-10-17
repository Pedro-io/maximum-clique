"""Estruturas compartilhadas entre os algoritmos: resultado e controle de tempo."""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class CliqueResult:
    """Saida padronizada de todos os algoritmos.

    Atributos:
        algorithm: nome do algoritmo.
        clique: vertices da melhor clique encontrada (indices do grafo original).
        optimal: True quando o algoritmo e exato e terminou dentro do limite de tempo.
        timed_out: True quando a busca foi interrompida pelo limite de tempo.
        time_s: tempo de parede em segundos (``time.perf_counter``).
        nodes: numero de nos da arvore de busca (exatos) ou de iteracoes (heuristicas).
            Metrica independente de hardware usada na analise experimental.
        extra: informacoes especificas de cada algoritmo.
    """

    algorithm: str
    clique: list[int]
    optimal: bool
    timed_out: bool
    time_s: float
    nodes: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.clique)


class SearchTimeout(Exception):
    """Sinaliza internamente que o limite de tempo foi atingido."""


class Deadline:
    """Controle de limite de tempo com verificacao amortizada.

    Consultar o relogio a cada no da busca seria caro; a verificacao ocorre a cada
    ``check_every`` chamadas de ``tick``.
    """

    __slots__ = ("limit", "start", "_end", "_count", "_every")

    def __init__(self, time_limit: float | None, check_every: int = 256) -> None:
        if time_limit is not None and time_limit <= 0:
            raise ValueError("time_limit deve ser positivo")
        self.limit = time_limit
        self.start = time.perf_counter()
        self._end = None if time_limit is None else self.start + time_limit
        self._count = 0
        self._every = check_every

    def tick(self) -> None:
        self._count += 1
        if self._end is not None and self._count % self._every == 0:
            if time.perf_counter() > self._end:
                raise SearchTimeout

    def expired(self) -> bool:
        return self._end is not None and time.perf_counter() > self._end

    @property
    def ticks(self) -> int:
        return self._count

    def elapsed(self) -> float:
        return time.perf_counter() - self.start
