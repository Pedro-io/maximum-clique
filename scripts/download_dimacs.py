"""Baixa instancias do benchmark DIMACS de clique e converte para o formato .clq.

Fonte: Network Repository (Rossi e Ahmed, 2015), colecao "dimacs".
    ROSSI, R. A.; AHMED, N. K. The Network Data Repository with Interactive
    Graph Analytics and Visualization. AAAI, 2015. https://networkrepository.com

Os valores de omega sao os otimos conhecidos da literatura, compilados em:
    JOHNSON, D. S.; TRICK, M. A. (Eds.). Cliques, Coloring, and Satisfiability:
    Second DIMACS Implementation Challenge. AMS, 1996.
    TOMITA, E.; SEKI, T. (DMTCS 2003) e SAN SEGUNDO et al. (2011), tabelas de resultados.

Seguranca: apenas nomes de uma lista fechada sao baixados, via HTTPS; o zip e
lido em memoria com limite de tamanho e somente o membro ``.mtx`` esperado e
extraido, evitando escrita de caminhos arbitrarios (zip slip).

Uso:
    python scripts/download_dimacs.py [--out data/dimacs]
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maxclique.graphio import read_mtx, write_dimacs  # noqa: E402

BASE_URL = "https://nrvis.com/download/data/dimacs/{}.zip"
MAX_ZIP_BYTES = 20 * 1024 * 1024

# nome DIMACS original -> (nome no Network Repository, omega conhecido, familia)
INSTANCES: dict[str, tuple[str, int, str]] = {
    "johnson8-2-4": ("johnson8-2-4", 4, "johnson"),
    "johnson8-4-4": ("johnson8-4-4", 14, "johnson"),
    "johnson16-2-4": ("johnson16-2-4", 8, "johnson"),
    "hamming6-2": ("hamming6-2", 32, "hamming"),
    "hamming6-4": ("hamming6-4", 4, "hamming"),
    "hamming8-2": ("hamming8-2", 128, "hamming"),
    "hamming8-4": ("hamming8-4", 16, "hamming"),
    "MANN_a9": ("MANN-a9", 16, "MANN"),
    "MANN_a27": ("MANN-a27", 126, "MANN"),
    "keller4": ("keller4", 11, "keller"),
    "brock200_1": ("brock200-1", 21, "brock"),
    "brock200_2": ("brock200-2", 12, "brock"),
    "brock200_3": ("brock200-3", 15, "brock"),
    "brock200_4": ("brock200-4", 17, "brock"),
    "c-fat200-1": ("c-fat200-1", 12, "c-fat"),
    "c-fat200-2": ("c-fat200-2", 24, "c-fat"),
    "c-fat200-5": ("c-fat200-5", 58, "c-fat"),
    "c-fat500-1": ("c-fat500-1", 14, "c-fat"),
    "p_hat300-3": ("p-hat300-3", 36, "p_hat"),
    "p_hat500-1": ("p-hat500-1", 9, "p_hat"),
    "p_hat700-1": ("p-hat700-1", 11, "p_hat"),
    "san200_0.7_1": ("san200-0-7-1", 30, "san"),
    "san200_0.7_2": ("san200-0-7-2", 18, "san"),
    "san200_0.9_1": ("san200-0-9-1", 70, "san"),
    "san200_0.9_2": ("san200-0-9-2", 60, "san"),
    "san200_0.9_3": ("san200-0-9-3", 44, "san"),
    "C125.9": ("C125-9", 34, "C"),
    "gen200_p0.9_44": ("gen200-p0-9-44", 44, "gen"),
    "gen200_p0.9_55": ("gen200-p0-9-55", 55, "gen"),
}


def fetch_zip(remote: str) -> bytes:
    url = BASE_URL.format(remote)
    req = urllib.request.Request(url, headers={"User-Agent": "maxclique-benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (URL fixa em HTTPS)
        data = resp.read(MAX_ZIP_BYTES + 1)
    if len(data) > MAX_ZIP_BYTES:
        raise ValueError(f"{remote}: arquivo excede o limite de tamanho")
    return data


def extract_mtx(data: bytes, remote: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        expected = f"{remote}.mtx"
        if expected not in zf.namelist():
            raise ValueError(f"{remote}: membro {expected} ausente no zip")
        info = zf.getinfo(expected)
        if info.file_size > 8 * MAX_ZIP_BYTES:
            raise ValueError(f"{remote}: conteudo descompactado excessivo")
        return zf.read(info)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "dimacs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, (remote, omega, family) in INSTANCES.items():
        target = args.out / f"{name}.clq"
        if not target.exists():
            mtx = extract_mtx(fetch_zip(remote), remote)
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp) / "g.mtx"
                tmp_path.write_bytes(mtx)
                g = read_mtx(tmp_path)
            write_dimacs(g, target, comments=[f"{name} (DIMACS), fonte: networkrepository.com", f"omega = {omega}"])
            print(f"baixado {name}: n={g.n} m={g.m}")
        rows.append({"instance": name, "family": family, "omega": omega})

    with open(args.out / "known_optima.csv", "w", newline="", encoding="ascii") as fh:
        writer = csv.DictWriter(fh, fieldnames=["instance", "family", "omega"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} instancias em {args.out}")


if __name__ == "__main__":
    main()
