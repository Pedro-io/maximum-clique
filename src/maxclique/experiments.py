"""Definicao e execucao dos experimentos computacionais.

Cada experimento gera um CSV em ``results/``. As execucoes sao distribuidas em
processos independentes (``ProcessPoolExecutor``); cada execucao individual e
sequencial, de modo que o tempo medido corresponde a um unico nucleo.

Execucao completa:
    python -m maxclique.experiments --workers 8
Execucao de experimentos especificos:
    python -m maxclique.experiments --only scaling dimacs
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .benchmark import run_row
from .generators import erdos_renyi, moon_moser, planted_clique
from .graphio import read_dimacs

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DIMACS_DIR = ROOT / "data" / "dimacs"

EXACT_FAST = ["bron_kerbosch", "carraghan_pardalos", "mcq"]
HEURISTICS = ["greedy", "grasp", "clique_removal"]
SEEDS = range(5)


# ---------------------------------------------------------------- jobs (top-level para serem serializaveis)

def _chain_random(alg: str, p: float, seed: int, ns: list[int], limit: float) -> list[dict]:
    """Executa ``alg`` em G(n, p) para n crescente, parando no primeiro timeout."""
    rows = []
    for n in ns:
        g = erdos_renyi(n, p, seed)
        row = run_row(alg, g, time_limit=limit, meta={"p": p, "seed": seed})
        rows.append(row)
        if row["timed_out"]:
            break
    return rows


def _heuristics_random(n: int, p: float, seed: int, algs: list[str]) -> list[dict]:
    g = erdos_renyi(n, p, seed)
    return [run_row(a, g, meta={"p": p, "seed": seed}) for a in algs]


def _single_random(alg: str, n: int, p: float, seed: int, limit: float) -> list[dict]:
    g = erdos_renyi(n, p, seed)
    return [run_row(alg, g, time_limit=limit, meta={"p": p, "seed": seed})]


def _dimacs(name: str, alg: str, limit: float, seed: int | None, omega: int, family: str) -> list[dict]:
    g = read_dimacs(DIMACS_DIR / f"{name}.clq")
    kwargs = {"seed": seed, "iterations": 500} if alg == "grasp" else {}
    meta = {"omega": omega, "family": family, "seed": seed}
    return [run_row(alg, g, time_limit=limit, meta=meta, **kwargs)]


def _grasp_alpha(name: str, alpha: float, ls: bool, seed: int, omega: int) -> list[dict]:
    from .heuristics import grasp

    g = read_dimacs(DIMACS_DIR / f"{name}.clq")
    r = grasp(g, iterations=200, alpha=alpha, seed=seed, local_search=ls)
    assert g.is_clique(r.clique)
    return [{
        "instance": name, "alpha": alpha, "local_search": ls, "seed": seed, "omega": omega,
        "size": r.size, "time_s": r.time_s,
    }]


def _grasp_convergence(name: str, seed: int, omega: int) -> list[dict]:
    from .heuristics import grasp

    g = read_dimacs(DIMACS_DIR / f"{name}.clq")
    r = grasp(g, iterations=2000, alpha=0.2, seed=seed)
    per_iter = r.time_s / max(r.nodes, 1)
    return [{"instance": name, "seed": seed, "omega": omega, "iteration": i + 1, "best": b,
             "time_s": (i + 1) * per_iter} for i, b in enumerate(r.extra["history"])]


def _planted(n: int, p: float, k: int, seed: int, limit: float) -> list[dict]:
    g, hidden = planted_clique(n, p, k, seed)
    rows = []
    for alg in ["mcq", *HEURISTICS]:
        row = run_row(alg, g, time_limit=limit if alg == "mcq" else None,
                      meta={"p": p, "k": k, "seed": seed})
        rows.append(row)
    omega = rows[0]["size"] if rows[0]["optimal"] else None
    for row in rows:
        row["omega"] = omega
    return rows


def _moon_moser(k: int, alg: str, limit: float) -> list[dict]:
    g = moon_moser(k)
    return [run_row(alg, g, time_limit=limit, meta={"k": k})]


# ---------------------------------------------------------------- definicao dos experimentos

def load_known_optima() -> dict[str, tuple[int, str]]:
    with open(DIMACS_DIR / "known_optima.csv", encoding="ascii") as fh:
        return {r["instance"]: (int(r["omega"]), r["family"]) for r in csv.DictReader(fh)}


def jobs_small() -> list[tuple]:
    """E1: instancias pequenas (n <= 30), todos os algoritmos incluindo forca bruta."""
    ns = list(range(6, 31, 2))
    jobs = [(_chain_random, (alg, 0.5, s, ns, 30.0)) for alg in ["brute_force", *EXACT_FAST] for s in SEEDS]
    jobs += [(_heuristics_random, (n, 0.5, s, HEURISTICS)) for n in ns for s in SEEDS]
    return jobs


SCALING_NS = [25, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000]
SCALING_PS = [0.1, 0.3, 0.5, 0.7, 0.9]


def jobs_scaling() -> list[tuple]:
    """E2: crescimento do tempo com n, para varias densidades."""
    jobs = [(_chain_random, (alg, p, s, SCALING_NS, 30.0)) for alg in EXACT_FAST for p in SCALING_PS for s in SEEDS]
    jobs += [(_heuristics_random, (n, p, s, HEURISTICS)) for n in SCALING_NS for p in SCALING_PS for s in SEEDS]
    return jobs


def jobs_density() -> list[tuple]:
    """E3: efeito da densidade com n fixo."""
    ps = [round(0.05 * i, 2) for i in range(1, 20)]
    jobs = [(_single_random, (alg, 60, p, s, 30.0)) for alg in EXACT_FAST for p in ps for s in SEEDS]
    jobs += [(_heuristics_random, (60, p, s, HEURISTICS)) for p in ps for s in SEEDS]
    jobs += [(_single_random, ("mcq", 150, p, s, 60.0)) for p in ps for s in SEEDS]
    jobs += [(_heuristics_random, (150, p, s, HEURISTICS)) for p in ps for s in SEEDS]
    return jobs


def jobs_dimacs() -> list[tuple]:
    """E4: benchmark DIMACS com otimos conhecidos."""
    jobs = []
    for name, (omega, family) in load_known_optima().items():
        for alg in [*EXACT_FAST, "greedy", "clique_removal"]:
            jobs.append((_dimacs, (name, alg, 60.0, None, omega, family)))
        for s in SEEDS:
            jobs.append((_dimacs, (name, "grasp", None, s, omega, family)))
    return jobs


GRASP_INSTANCES = ["brock200_1", "brock200_4", "C125.9", "keller4", "p_hat300-3",
                   "san200_0.7_2", "san200_0.9_3", "gen200_p0.9_44"]


def jobs_grasp() -> list[tuple]:
    """E5: sensibilidade do GRASP ao alpha e ablacao da busca local."""
    opt = load_known_optima()
    alphas = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    return [(_grasp_alpha, (name, a, ls, s, opt[name][0]))
            for name in GRASP_INSTANCES for a in alphas for ls in (True, False) for s in SEEDS]


def jobs_convergence() -> list[tuple]:
    """E6: convergencia do GRASP (melhor solucao por iteracao)."""
    opt = load_known_optima()
    return [(_grasp_convergence, (name, s, opt[name][0])) for name in GRASP_INSTANCES for s in SEEDS]


def jobs_planted() -> list[tuple]:
    """E7: recuperacao de clique plantada em G(200, 1/2)."""
    return [(_planted, (200, 0.5, k, s, 60.0)) for k in range(4, 41, 2) for s in range(10)]


def jobs_moon_moser() -> list[tuple]:
    """E8: pior caso da enumeracao (grafos de Moon-Moser, 3^(n/3) cliques maximais)."""
    return [(_moon_moser, (k, alg, 60.0)) for k in range(1, 16) for alg in EXACT_FAST]


EXPERIMENTS = {
    "small": jobs_small,
    "scaling": jobs_scaling,
    "density": jobs_density,
    "dimacs": jobs_dimacs,
    "grasp_alpha": jobs_grasp,
    "grasp_convergence": jobs_convergence,
    "planted": jobs_planted,
    "moon_moser": jobs_moon_moser,
}


# ---------------------------------------------------------------- execucao

def environment_info() -> dict:
    cpu = platform.processor()
    try:
        with open("/proc/cpuinfo", encoding="ascii", errors="ignore") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
    }


def run_experiment(name: str, workers: int) -> Path:
    jobs = EXPERIMENTS[name]()
    rows: list[dict] = []
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(fn, *args) for fn, args in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            rows.extend(fut.result())
            if i % max(1, len(jobs) // 10) == 0:
                print(f"  [{name}] {i}/{len(jobs)} jobs ({time.perf_counter() - start:.0f}s)", flush=True)
    import pandas as pd

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{name}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{name}: {len(rows)} linhas em {time.perf_counter() - start:.0f}s -> {out.name}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa os experimentos e grava CSVs em results/.")
    parser.add_argument("--only", nargs="*", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    info = environment_info() | {"workers": args.workers}
    (RESULTS / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    for name in args.only:
        run_experiment(name, args.workers)


if __name__ == "__main__":
    main()
