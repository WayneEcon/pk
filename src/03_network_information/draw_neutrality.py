#!/usr/bin/env python3
from __future__ import annotations
"""
Draw global centrality rankings over time for top countries.

Produces 3 figures under src/03_network_information/outputs/neutrality/:
  - global_degree.png
  - global_betweenness.png
  - global_pagerank.png

Data source:
  src/03_network_information/outputs/node_centrality_information.csv

Ranking logic:
  - For each metric and each year, compute ranks (1 = highest)
  - Select up to top_k countries based on frequency of appearing in the
    top rank_threshold across all years (ties by average rank when appearing)
  - Plot only ranks <= rank_threshold; others become gaps (country dropped
    from top list that year)
"""
import argparse
from pathlib import Path
from typing import List, Dict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
CENTRALITY_CSV = ROOT / 'src/03_network_information/outputs/node_centrality_information.csv'
OUT_DIR = ROOT / 'src/03_network_information/outputs/neutrality'
EDGES_DIR = ROOT / 'src/02_network_construction/outputs/networks'

# Fixed country pool (ISO3) to ensure three charts use the same set
FIXED_CODES = [
    'CHN','USA','RUS','JPN','KOR','IND','SAU','AUS','CAN',
    'DEU','FRA','ESP','ITA','BEL','IRN','NLD','TUR','SGP','GBR','IDN'
]

def load_data() -> pd.DataFrame:
    df = pd.read_csv(CENTRALITY_CSV)
    cols = {c.lower(): c for c in df.columns}
    df = df.rename(columns={
        cols.get('country_code', 'country_code'): 'country_code',
        cols.get('country_name', 'country_name'): 'country_name',
        cols.get('year', 'year'): 'year',
        cols.get('total_degree', 'total_degree'): 'total_degree',
        cols.get('betweenness_centrality', 'betweenness_centrality'): 'betweenness_centrality',
        cols.get('pagerank_centrality', 'pagerank_centrality'): 'pagerank_centrality',
        cols.get('norm_total_degree', 'norm_total_degree'): 'norm_total_degree',
    })
    return df


# ---------- Global assortativity and centralization (new) ----------
def _load_graph_year(year: int):
    import networkx as nx
    edges_path = EDGES_DIR / f'edges_{year}.csv'
    if not edges_path.exists():
        return None, None
    df = pd.read_csv(edges_path)
    cols = {c.lower(): c for c in df.columns}
    s = cols.get('source') or cols.get('exporter') or 'source'
    t = cols.get('target') or cols.get('importer') or 'target'
    w = cols.get('weight') or cols.get('value_usd') or 'weight'
    Gd = nx.DiGraph()
    for r in df[[s, t, w]].itertuples(index=False):
        i, j, val = r[0], r[1], float(r[2])
        if i == j or val <= 0:
            continue
        if Gd.has_edge(i, j):
            Gd[i][j]['weight'] += val
        else:
            Gd.add_edge(i, j, weight=val)
    Gu = Gd.to_undirected()
    return Gd, Gu


def _node_strength(Gd) -> dict:
    s = {}
    for n in Gd.nodes():
        w_out = sum(d.get('weight', 0.0) for _, _, d in Gd.out_edges(n, data=True))
        w_in = sum(d.get('weight', 0.0) for _, _, d in Gd.in_edges(n, data=True))
        s[n] = w_in + w_out
    return s


def _assortativity_strength(Gd, Gu) -> float:
    # correlation between node strength and weighted avg neighbor strength
    import numpy as np
    s = _node_strength(Gd)
    if len(Gu) == 0:
        return float('nan')
    x, y = [], []
    for i in Gu.nodes():
        neigh = list(Gu.neighbors(i))
        if not neigh:
            continue
        wsum = 0.0
        acc = 0.0
        for j in neigh:
            w_ij = 0.0
            if Gd.has_edge(i, j):
                w_ij += Gd[i][j].get('weight', 0.0)
            if Gd.has_edge(j, i):
                w_ij += Gd[j][i].get('weight', 0.0)
            wsum += w_ij
            acc += w_ij * s.get(j, 0.0)
        if wsum <= 0:
            continue
        knn = acc / wsum
        x.append(s.get(i, 0.0))
        y.append(knn)
    if len(x) < 3:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def _degree_assortativity(Gu) -> float:
    import networkx as nx
    if Gu is None or Gu.number_of_edges() == 0:
        return float('nan')
    try:
        return float(nx.degree_assortativity_coefficient(Gu, weight='weight'))
    except Exception:
        return float('nan')


def _centralization_degree(Gu) -> float:
    if Gu is None or Gu.number_of_nodes() == 0:
        return float('nan')
    deg = dict(Gu.degree())
    max_deg = max(deg.values()) if deg else 0
    n = len(deg)
    S = sum(max_deg - d for d in deg.values())
    denom = (n - 1) * (n - 2) if n >= 3 else 1
    return float(S / denom)


def _centralization_strength(Gd) -> float:
    s = _node_strength(Gd)
    if not s:
        return float('nan')
    max_s = max(s.values())
    n = len(s)
    S = sum(max_s - v for v in s.values())
    sum_s = sum(s.values())
    denom = (n - 1) * max_s - (sum_s - max_s)
    if denom <= 0:
        denom = (n - 1) * max_s + 1e-12
    return float(S / denom)


def compute_assort_centralization(years: list[int]) -> pd.DataFrame:
    rows = []
    for y in years:
        Gd, Gu = _load_graph_year(y)
        if Gd is None:
            continue
        r_deg = _degree_assortativity(Gu)
        r_str = _assortativity_strength(Gd, Gu)
        c_deg = _centralization_degree(Gu)
        c_str = _centralization_strength(Gd)
        rows.append({'year': y,
                     'assort_degree': r_deg,
                     'assort_strength': r_str,
                     'centralization_degree': c_deg,
                     'centralization_strength': c_str})
    return pd.DataFrame(rows).sort_values('year')


def plot_assort_and_centralization(df_ac: pd.DataFrame, outfile: Path):
    # One figure, three panels (A)(B)(C)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    years = df_ac['year'].astype(int).tolist()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=200)

    # (A) Degree assortativity
    ax = axes[0]
    ax.plot(years, df_ac['assort_degree'], marker='o', color='#2b8cbe', linewidth=1.8)
    ax.set_title('(A) Degree assortativity', fontsize=12, loc='left')
    ax.set_xlabel('Year'); ax.set_ylabel('r')
    ax.axhline(0.0, color='gray', linestyle='--', linewidth=1)
    ax.grid(True, axis='y', linestyle=':', alpha=0.5)

    # (B) Strength assortativity (node strength vs. neighbor strength)
    ax = axes[1]
    ax.plot(years, df_ac['assort_strength'], marker='o', color='#41ab5d', linewidth=1.8)
    ax.set_title('(B) Strength assortativity', fontsize=12, loc='left')
    ax.set_xlabel('Year'); ax.set_ylabel('corr')
    ax.axhline(0.0, color='gray', linestyle='--', linewidth=1)
    ax.grid(True, axis='y', linestyle=':', alpha=0.5)

    # (C) Network centralization (degree + strength)
    ax = axes[2]
    ax.plot(years, df_ac['centralization_degree'], marker='o', color='#756bb1', linewidth=1.8, label='Degree')
    ax.plot(years, df_ac['centralization_strength'], marker='s', color='#de2d26', linewidth=1.8, label='Strength')
    ax.set_title('(C) Network centralization', fontsize=12, loc='left')
    ax.set_xlabel('Year'); ax.set_ylabel('Centralization')
    ax.grid(True, axis='y', linestyle=':', alpha=0.5)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(outfile, facecolor='white')
    plt.close(fig)


def _short_label(code: str, name: str) -> str:
    overrides_code = {
        'USA': 'USA', 'GBR': 'UK', 'ARE': 'UAE', 'KOR': 'Korea', 'RUS': 'Russia',
        'DEU': 'Germany', 'FRA': 'France', 'ESP': 'Spain', 'ITA': 'Italy',
        'JPN': 'Japan', 'CHN': 'China', 'IND': 'India', 'CAN': 'Canada', 'AUS': 'Australia',
        'MEX': 'Mexico', 'NLD': 'Netherlands', 'TUR': 'Turkey', 'KWT': 'Kuwait',
        'SAU': 'Saudi', 'VNM': 'Vietnam', 'ZAF': 'South Africa'
    }
    if code in overrides_code:
        return overrides_code[code]
    n = (name or '').strip()
    rep = {
        'United States': 'USA', 'United Kingdom': 'UK', 'Russian Federation': 'Russia',
        'United Arab Emirates': 'UAE', 'Republic of Korea': 'Korea', 'Korea, Rep.': 'Korea',
        'Korea, Republic of': 'Korea', 'Viet Nam': 'Vietnam', 'Iran, Islamic Rep.': 'Iran',
        'Hong Kong SAR, China': 'Hong Kong'
    }
    if n in rep:
        return rep[n]
    if ',' in n:
        n = n.split(',')[0].strip()
    if ' (' in n:
        n = n.split(' (')[0].strip()
    if len(n) > 14 and ' ' in n:
        n = n.split(' ')[0]
    return n or code

def select_countries(df: pd.DataFrame, metric: str, years: List[int], top_k: int = 20, rank_threshold: int = 20) -> List[str]:
    records = []
    for y in years:
        d = df[df['year'] == y][['country_code', metric]].dropna()
        d = d.sort_values(metric, ascending=False)
        d['rank'] = np.arange(1, len(d) + 1)
        d = d[d['rank'] <= rank_threshold]
        records.append(d)
    if not records:
        return []
    top_union = pd.concat(records, ignore_index=True)
    agg = (
        top_union.groupby('country_code')
        .agg(freq=('rank','count'), avg_rank=('rank','mean'), avg_metric=(metric,'mean'))
        .reset_index()
    )
    sel = agg.sort_values(['freq','avg_rank','avg_metric'], ascending=[False, True, False]).head(top_k)
    return sel['country_code'].tolist()

def build_rank_panel(df: pd.DataFrame, metric: str, countries: List[str], years: List[int], rank_threshold: int = 20) -> pd.DataFrame:
    panel = pd.DataFrame(index=years, columns=countries, dtype=float)
    for y in years:
        d = df[df['year'] == y][['country_code', metric]].dropna()
        d = d.sort_values(metric, ascending=False)
        d['rank'] = np.arange(1, len(d) + 1)
        rmap: Dict[str, float] = d.set_index('country_code')['rank'].to_dict()
        for c in countries:
            r = rmap.get(c, np.nan)
            if pd.notna(r) and r > rank_threshold:
                r = np.nan
            panel.loc[y, c] = r
    return panel

def plot_rank_lines(panel: pd.DataFrame, country_names: Dict[str,str], title: str, outfile: Path, rank_threshold: int = 10):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    years = panel.index.tolist()
    fig, ax = plt.subplots(figsize=(12,6), dpi=200)
    colors = plt.get_cmap('tab20')(np.linspace(0,1, min(20, panel.shape[1])))
    for i, code in enumerate(panel.columns):
        yvals = panel[code].values.astype(float)
        yints = np.where(np.isfinite(yvals), np.round(yvals), np.nan)
        ax.plot(years, yints, marker='o', markersize=3, linewidth=1.8, color=colors[i % len(colors)], label=country_names.get(code, code))
    # Centered title
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Year')
    ax.set_ylabel('Rank')
    # Integer y ticks 1..rank_threshold, no decimals
    ax.set_yticks(list(range(1, rank_threshold+1)))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{int(x)}" if 0.5 < x <= rank_threshold + 0.5 else ""))
    # Ensure 1 is at the top: set normal limits then invert once
    ax.set_ylim(0.5, rank_threshold + 0.5)
    ax.invert_yaxis()
    ax.grid(True, axis='y', linestyle=':', alpha=0.5)
    ax.set_xticks(years)
    for tick in ax.get_xticklabels():
        tick.set_rotation(45)
        tick.set_fontsize(8)
    # Reserve right space for tall legend and scale font to fill height
    fig.subplots_adjust(right=0.78)
    nlabels = panel.shape[1]
    fig_w, fig_h = fig.get_size_inches()
    ax_pos = ax.get_position()
    ax_h_in = fig_h * (ax_pos.y1 - ax_pos.y0)
    target_points_total = ax_h_in * 72 * 0.92
    per_label = max(nlabels, 1)
    est_fs = target_points_total / (per_label * 1.15)
    fs = float(np.clip(est_fs, 8.0, 12.0))
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=fs, ncol=1, frameon=False,
              borderaxespad=0.0, handlelength=2.0, handletextpad=0.6, markerscale=1.2, labelspacing=0.5)
    fig.tight_layout()
    fig.savefig(outfile, facecolor='white')
    plt.close(fig)

def run(top_k:int=20, rank_threshold:int=10, start:int|None=None, end:int|None=None):
    df = load_data()
    all_years = sorted(df['year'].unique().tolist())
    years = [y for y in all_years if (start is None or y >= start) and (end is None or y <= end)]
    raw_names = df.drop_duplicates('country_code').set_index('country_code')['country_name'].to_dict()
    name_map = {cc: _short_label(cc, raw_names.get(cc, cc)) for cc in raw_names.keys()}

    # Enforce fixed country set across all metrics; filter to those present in data
    available = set(df['country_code'].unique())
    fixed_list = [c for c in FIXED_CODES if c in available]
    tasks = [
        ('total_degree', 'Global Degree Rankings', OUT_DIR / 'global_degree.png'),
        ('betweenness_centrality', 'Global Betweenness Rankings', OUT_DIR / 'global_betweenness.png'),
        ('pagerank_centrality', 'Global PageRank Rankings', OUT_DIR / 'global_pagerank.png'),
    ]
    for metric, title, path in tasks:
        countries = fixed_list if fixed_list else select_countries(df, metric, years, top_k=top_k, rank_threshold=rank_threshold)
        if not countries:
            continue
        panel = build_rank_panel(df, metric, countries, years, rank_threshold=rank_threshold)
        plot_rank_lines(panel, name_map, title, path, rank_threshold=rank_threshold)

    # Also compute and plot assortativity + centralization triptych
    df_ac = compute_assort_centralization(years)
    if not df_ac.empty:
        plot_assort_and_centralization(df_ac, OUT_DIR / 'fig_assortativity_centralization.png')

def main():
    p = argparse.ArgumentParser(description='Draw global centrality rankings over time')
    p.add_argument('--top', type=int, default=20, help='number of countries to show (default: 20)')
    p.add_argument('--rank-threshold', type=int, default=10, help='max rank to display (default: 10)')
    p.add_argument('--start', type=int, default=None, help='start year (default: min year)')
    p.add_argument('--end', type=int, default=None, help='end year (default: max year)')
    args = p.parse_args()
    run(top_k=args.top, rank_threshold=args.rank_threshold, start=args.start, end=args.end)

if __name__ == '__main__':
    main()
