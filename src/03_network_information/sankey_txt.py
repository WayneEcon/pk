#!/usr/bin/env python3
from __future__ import annotations
"""
Export SankeyMATIC lines using node labels = "<YEAR> <Top3 ISO codes>".

Reads per-year community assignments under:
  src/03_network_information/outputs/community/full/communities_{year}.csv

Outputs under alluvial/:
  - sankeymatic_flows_{first}_{last}_count_labeled.txt
  - sankeymatic_flows_{first}_{last}_strength_labeled.txt
"""
import sys, re
from pathlib import Path
import pandas as pd
import numpy as np

DEFAULT_YEARS = [2001, 2007, 2011, 2016, 2020, 2022, 2024]

def load_comm(year: int, base: Path) -> pd.DataFrame:
    path = base / f"communities_{year}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    ctry = cols.get("country", None) or "country"
    cid = cols.get("community_id", None) or "community_id"
    strength = cols.get("strength", None) or "strength"
    out = df.rename(columns={ctry: "country", cid: "community_id", strength: "strength"})[[
        "country", "community_id", "strength"
    ]].copy()
    out["strength"] = pd.to_numeric(out["strength"], errors="coerce").fillna(0.0)
    return out

def norm_comm_id(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    s = str(v)
    return re.sub(r"\.0$", "", s)

def build_wide_and_labels(years: list[int], comm_dir: Path):
    wide = None
    label_map: dict[tuple[int, str], str] = {}
    for y in years:
        df = load_comm(y, comm_dir)
        top = (
            df.sort_values(["community_id", "strength"], ascending=[True, False])
              .groupby("community_id")
              .apply(lambda g: "/".join(g["country"].astype(str).head(3).tolist()))
              .reset_index(name="top3")
        )
        for _, r in top.iterrows():
            cid = norm_comm_id(r["community_id"])
            label_map[(y, cid)] = f"{y} {r['top3']}"
        tmp = df[["country", "community_id", "strength"]].copy()
        tmp = tmp.rename(columns={
            "community_id": f"comm_{y}",
            "strength": f"strength_{y}",
        })
        wide = tmp if wide is None else wide.merge(tmp, on="country", how="outer")
    return wide, label_map

def export_lines(wide: pd.DataFrame, years: list[int], out_count: Path, out_strength: Path, labels: dict[tuple[int,str], str]):
    lines_count, lines_strength = [], []
    for i in range(len(years) - 1):
        y1, y2 = years[i], years[i+1]
        c1, c2 = f"comm_{y1}", f"comm_{y2}"
        s1, s2 = f"strength_{y1}", f"strength_{y2}"
        df = wide[["country", c1, c2, s1, s2]].dropna(subset=[c1, c2]).copy()
        cnt = df.groupby([c1, c2]).size().reset_index(name="value")
        for _, r in cnt.iterrows():
            src_id = norm_comm_id(r[c1]); tgt_id = norm_comm_id(r[c2])
            src = labels.get((y1, src_id), f"{y1} C{src_id}")
            tgt = labels.get((y2, tgt_id), f"{y2} C{tgt_id}")
            lines_count.append(f"{src} [{int(r['value'])}] {tgt}")
        def srow(g: pd.DataFrame):
            a = pd.to_numeric(g[s1], errors="coerce").fillna(0.0)
            b = pd.to_numeric(g[s2], errors="coerce").fillna(0.0)
            return float(((a + b)/2.0).sum())
        s_df = df.groupby([c1, c2]).apply(srow).reset_index(name="value")
        for _, r in s_df.iterrows():
            src_id = norm_comm_id(r[c1]); tgt_id = norm_comm_id(r[c2])
            src = labels.get((y1, src_id), f"{y1} C{src_id}")
            tgt = labels.get((y2, tgt_id), f"{y2} C{tgt_id}")
            lines_strength.append(f"{src} [{float(r['value']):.1f}] {tgt}")
    out_count.write_text("\n".join(lines_count) + "\n", encoding="utf-8")
    out_strength.write_text("\n".join(lines_strength) + "\n", encoding="utf-8")

def main(argv: list[str]):
    years = [int(a) for a in argv] if argv else DEFAULT_YEARS
    root = Path(__file__).resolve().parents[2]
    comm_dir = root / "src" / "03_network_information" / "outputs" / "community" / "full"
    out_dir  = root / "src" / "03_network_information" / "outputs" / "community" / "alluvial"
    out_dir.mkdir(parents=True, exist_ok=True)
    wide, labels = build_wide_and_labels(years, comm_dir)
    out1 = out_dir / f"sankeymatic_flows_{years[0]}_{years[-1]}_count_labeled.txt"
    out2 = out_dir / f"sankeymatic_flows_{years[0]}_{years[-1]}_strength_labeled.txt"
    export_lines(wide, years, out1, out2, labels)
    print("Exported:", out1)
    print("Exported:", out2)

if __name__ == '__main__':
    main(sys.argv[1:])
