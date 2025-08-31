"""
Batch community detection for selected years on full networks.

Years: 2001, 2007, 2011, 2016, 2020, 2022, 2024 (strict whitelist).
Algorithms: Louvain (python-louvain). No fallback allowed.

Inputs
- Full network edges: src/02_network_construction/outputs/networks/edges_{year}.csv

Outputs under src/03_network_information/outputs/community/
- full/communities_{year}.csv (columns: country, community_id, strength)
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import networkx as nx
import pandas as pd


SELECTED_YEARS = [2001, 2007, 2011, 2016, 2020, 2022, 2024]

ROOT = Path(__file__).resolve().parents[2]
FULL_DIR = ROOT / "src" / "02_network_construction" / "outputs" / "networks"

OUT_BASE = Path(__file__).resolve().parent / "outputs" / "community" / "gephi_clusters"
OUT_BASE.mkdir(parents=True, exist_ok=True)


def load_edges_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize columns
    cols = {c.lower(): c for c in df.columns}
    src = cols.get("source", None) or cols.get("exporter") or "source"
    tgt = cols.get("target", None) or cols.get("importer") or "target"
    w = cols.get("weight", None) or cols.get("value_usd") or "weight"
    return df.rename(columns={src: "source", tgt: "target", w: "weight"})[["source", "target", "weight"]]


def build_graph(df: pd.DataFrame) -> Tuple[nx.DiGraph, nx.Graph]:
    Gd = nx.DiGraph()
    for r in df.itertuples(index=False):
        i, j, w = r.source, r.target, float(r.weight)
        if w <= 0 or i == j:
            continue
        if Gd.has_edge(i, j):
            Gd[i][j]["weight"] += w
        else:
            Gd.add_edge(i, j, weight=w)
    Gu = Gd.to_undirected()
    return Gd, Gu


def node_strength(Gd: nx.DiGraph) -> Dict[str, float]:
    s = {}
    for n in Gd.nodes():
        w_out = sum(d.get("weight", 0.0) for _, _, d in Gd.out_edges(n, data=True))
        w_in = sum(d.get("weight", 0.0) for _, _, d in Gd.in_edges(n, data=True))
        s[n] = w_in + w_out
    return s


def run_louvain(Gu: nx.Graph, weight: str = "weight") -> Tuple[List[set], str]:
    try:
        import community as community_louvain  # python-louvain
    except Exception as e:
        raise RuntimeError(
            "Louvain package (python-louvain) not available. Per instruction, no fallback is allowed."
        ) from e
    part = community_louvain.best_partition(Gu, weight=weight)
    # convert partition dict -> list of sets
    comm_map: Dict[int, set] = {}
    for n, cid in part.items():
        comm_map.setdefault(cid, set()).add(n)
    comms = list(comm_map.values())
    return comms, "louvain"


def compute_year_full(year: int, edges_dir: Path, out_dir: Path) -> Dict:
    edges_path = edges_dir / f"edges_{year}.csv"
    if not edges_path.exists():
        raise FileNotFoundError(edges_path)
    df = load_edges_csv(edges_path)
    Gd, Gu = build_graph(df)
    comms, algo = run_louvain(Gu, weight="weight")
    from networkx.algorithms.community.quality import modularity
    Q = modularity(Gu, comms, weight="weight") if Gu.number_of_edges() > 0 else 0.0

    strengths = node_strength(Gd)
    # map node -> community id
    node_comm: Dict[str, int] = {}
    for cid, cset in enumerate(comms, start=1):
        for n in cset:
            node_comm[n] = cid
    rows = [{"country": n, "community_id": node_comm.get(n, -1), "strength": strengths.get(n, 0.0)} for n in Gu.nodes()]
    pd.DataFrame(rows).sort_values(["community_id", "strength"], ascending=[True, False]).to_csv(out_dir / f"communities_{year}.csv", index=False)

    # summary
    sizes = sorted([len(c) for c in comms], reverse=True)
    return {
        "layer": "full",
        "year": year,
        "nodes": Gu.number_of_nodes(),
        "edges": Gu.number_of_edges(),
        "num_communities": len(comms),
        "top3_sizes": sizes[:3],
        "modularity_Q": float(Q),
        "algorithm_used": algo,
    }


def main():
    # Full network only (no summaries saved as per instruction)
    for y in SELECTED_YEARS:
        compute_year_full(y, FULL_DIR, OUT_BASE)


if __name__ == "__main__":
    main()
