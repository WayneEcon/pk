#!/usr/bin/env python3
"""
Gephi风格的骨干网络可视化模块（基于GPT建议优化版）
========================================================

根据网络可视化最佳实践重构：
1. 对Disparity Filter使用OR规则和更合理的α值
2. 只绘制最大连通分量，移除孤立节点
3. 使用权重参与的Fruchterman-Reingold布局
4. 优化节点大小、边宽度和标签策略
5. 支持权重log变换以防止极值影响布局

作者：Energy Network Analysis Team
基于GPT5反馈优化
"""

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
import matplotlib.cm as cm

logger = logging.getLogger(__name__)

# 设置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_full_undirected_network(year: int = 2020) -> Optional[nx.Graph]:
    """
    按GPT5建议：从完整网络数据构建全量无向加权图
    
    关键步骤：
    1. 读全量边（去自环）
    2. 有向→无向：w_ij = x_ij + x_ji  
    3. 权重平滑：w = log1p(w)
    """
    try:
        # 完整网络数据路径
        base_path = Path("../02_network_construction/outputs/networks")
        edges_file = base_path / f"edges_{year}.csv" 
        nodes_file = base_path / f"nodes_{year}.csv"
        
        if not edges_file.exists() or not nodes_file.exists():
            raise FileNotFoundError(f"缺少{year}年数据文件")
            
        # 读取数据
        edges_df = pd.read_csv(edges_file)
        nodes_df = pd.read_csv(nodes_file)
        
        if edges_df.empty:
            logger.warning(f"   边数据为空")
            return None
        
        logger.info(f"📊 读取全量数据: {len(nodes_df)}节点, {len(edges_df)}边")
        
        # 去自环
        edges_df = edges_df[edges_df['source'] != edges_df['target']]
        logger.info(f"📊 去自环后: {len(edges_df)}边")
        
        # 构建无向图：有向→无向，合并双向边权重
        Gu = nx.Graph()
        
        # 添加节点
        for _, row in nodes_df.iterrows():
            Gu.add_node(row['country_code'], 
                       name=row.get('country_name', row['country_code']),
                       country_name=row.get('country_name', row['country_code']),
                       region=row.get('region', 'Other'),
                       total_strength=row.get('total_strength', 0))
        
        # 合并双向边权重：w_ij = x_ij + x_ji
        edge_weights = {}
        for _, row in edges_df.iterrows():
            source, target = row['source'], row['target']
            if source in Gu.nodes and target in Gu.nodes:
                # 标准化边表示（小节点在前）
                edge_key = tuple(sorted([source, target]))
                if edge_key not in edge_weights:
                    edge_weights[edge_key] = 0.0
                edge_weights[edge_key] += row['weight']
        
        # 添加合并后的边，权重平滑处理
        for (u, v), weight in edge_weights.items():
            w_smoothed = np.log1p(weight)  # log1p平滑
            Gu.add_edge(u, v, weight=weight, w=w_smoothed)
        
        logger.info(f"✅ 构建全量无向图: {Gu.number_of_nodes()}节点, {Gu.number_of_edges()}边")
        
        return Gu
        
    except Exception as e:
        logger.error(f"   构建全量无向图失败: {e}")
        return None


def apply_backbone_algorithm(G: nx.Graph, algorithm: str, **params) -> Optional[nx.Graph]:
    """
    对完整网络应用骨干网络提取算法
    """
    try:
        # 导入算法模块
        from algorithms import disparity_filter, maximum_spanning_tree, symmetrize_graph
        
        if algorithm == 'disparity_filter':
            alpha = params.get('alpha', 0.2)  # 使用更合理的α值
            logger.info(f"   应用Disparity Filter (α={alpha})...")
            G_backbone = disparity_filter(G, alpha=alpha, fdr_correction=True)
            
        elif algorithm == 'mst':
            logger.info(f"   应用Maximum Spanning Tree...")
            if G.is_directed():
                G_sym = symmetrize_graph(G, method='max')
                G_backbone = maximum_spanning_tree(G_sym)
            else:
                G_backbone = maximum_spanning_tree(G)
                
        
        else:
            logger.error(f"   未知算法: {algorithm}")
            return None
        
        # 转换为无向图并处理边权重
        if G_backbone.is_directed():
            G_undirected = nx.Graph()
            G_undirected.add_nodes_from(G_backbone.nodes(data=True))
            
            for u, v, d in G_backbone.edges(data=True):
                weight = d.get('weight', 1.0)
                w = d.get('w', np.log1p(weight))
                
                if G_undirected.has_edge(u, v):
                    G_undirected[u][v]['weight'] += weight
                    G_undirected[u][v]['w'] += w
                else:
                    G_undirected.add_edge(u, v, weight=weight, w=w)
            
            G_backbone = G_undirected
        
        # 确保权重属性
        for u, v, d in G_backbone.edges(data=True):
            if 'w' not in d:
                d['w'] = np.log1p(d.get('weight', 1.0))
        
        # 只保留最大连通分量
        if G_backbone.number_of_edges() == 0:
            logger.warning(f"   骨干网络无边，跳过")
            return None
        
        # 获取最大连通分量
        largest_cc = max(nx.connected_components(G_backbone), key=len)
        if len(largest_cc) < 5:  # 连通分量太小
            logger.warning(f"   最大连通分量只有{len(largest_cc)}个节点，跳过")
            return None
        
        G_giant = G_backbone.subgraph(largest_cc).copy()
        
        # 保留1-core（包含叶子节点），让图更丰富
        G_final = nx.k_core(G_giant, k=1)
        
        logger.info(f"   骨干网络处理完成: {G_final.number_of_nodes()}节点, {G_final.number_of_edges()}边")
        return G_final
        
    except Exception as e:
        logger.error(f"   应用{algorithm}算法失败: {e}")
        return None

def apply_gpt5_disparity_backbone(G: nx.Graph, gamma: float = 0.20) -> nx.Graph:
    """
    按GPT5要求实现的Disparity Filter：温和参数 + OR规则
    
    关键要求：
    1. γ≈0.15-0.25（温和，确保丰满）
    2. OR规则（任一端显著就保留）
    3. 基于全量网络的真实k_i, s_i
    
    Args:
        G: 全量无向图（必须有'w'权重属性）
        gamma: 显著性阈值，GPT5建议0.15-0.25
        
    Returns:
        骨干网络
    """
    logger.info(f"🔍 GPT5版Disparity Filter开始 (γ={gamma}, OR规则)...")
    
    # 计算每个节点的度和强度（基于全量网络）
    degree = dict(G.degree())
    strength = {}
    for node in G.nodes():
        strength[node] = sum(d['w'] for _, _, d in G.edges(node, data=True))
    
    # 收集显著边（OR规则）
    significant_edges = set()
    total_edges = G.number_of_edges()
    
    for u, v, d in G.edges(data=True):
        w = d['w']  # 使用log1p平滑后的权重
        
        # 计算两端的p值
        p_values = []
        for node in (u, v):
            k = degree[node]
            s = strength[node]
            
            if k <= 1 or s <= 0:
                p_val = 0.0  # 度为1或强度为0，默认显著
            else:
                p_ij = w / s
                # Serrano et al. 2009: P(X >= p_ij) = (1 - p_ij)^(k-1)
                p_val = (1.0 - p_ij) ** (k - 1) if p_ij < 1.0 else 0.0
            
            p_values.append(p_val)
        
        # OR规则：任一端显著（p值小于γ）就保留
        if min(p_values) < gamma:
            significant_edges.add((u, v))
    
    # 构建骨干网络
    H = nx.Graph()
    H.add_nodes_from(G.nodes(data=True))
    
    for u, v in significant_edges:
        H.add_edge(u, v, **G[u][v])
    
    retention_rate = len(significant_edges) / total_edges if total_edges > 0 else 0
    
    logger.info(f"✅ Disparity骨干提取完成:")
    logger.info(f"   原始边: {total_edges:,} → 骨干边: {len(significant_edges):,}")
    logger.info(f"   保留率: {retention_rate:.1%}")
    
    return H


def create_gpt5_perfect_ball_visualization(G: nx.Graph, 
                                         title: str,
                                         output_path: Path,
                                         gamma: float = 0.20,
                                         name_map: dict = None) -> None:
    """
    按GPT5"最小改动补丁"创建完美球状可视化
    
    核心改进:
    1. 更强重力+等轴圆化 -> 规规矩矩大球
    2. 全标所有国家+白描边+防重叠 -> 人人有名且不糊
    3. 更大画布导出高清图片
    """
    
    # 网络预处理 (保持GPT5建议的1-core)
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    avg_degree = (2 * n_edges) / n_nodes if n_nodes > 0 else 0
    
    logger.info(f"🎯 网络检查: n={n_nodes}, m={n_edges}, avg_deg={avg_degree:.2f}")
    
    # 只保留最大连通分量
    if not nx.is_connected(G):
        largest_cc = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest_cc).copy()
        avg_degree = (2 * G.number_of_edges()) / G.number_of_nodes()
        logger.info(f"🔗 连通分量: {G.number_of_nodes()}节点, {G.number_of_edges()}边, avg_deg={avg_degree:.2f}")
    
    # 保留1-core（包含叶子，让图"丰满"）
    G = nx.k_core(G, k=1)
    
    if G.number_of_nodes() < 3:
        logger.error("❌ 网络太小，无法可视化")
        return
    
    # ===== 1) GPT5布局改进：更强重力+等轴圆化 =====
    
    # 给布局用的平滑权重（避免一条超级大边把图拉塌）
    for u, v, d in G.edges(data=True):
        d['_w4layout'] = (d['w'] ** 0.6)  # GPT5建议
    
    # ForceAtlas2（fa2_modified，调整参数适配限制）
    try:
        from fa2_modified import ForceAtlas2
        fa2 = ForceAtlas2(
            linLogMode=False,             # fa2_modified不支持，但用其他参数补偿
            adjustSizes=False,            # fa2_modified不支持，但用其他参数补偿  
            strongGravityMode=True,       # 关键：强重力
            gravity=5.0,                  # GPT5建议4~7，越大越"球"
            scalingRatio=2.0,             # GPT5建议2~4，越小越紧凑
            edgeWeightInfluence=1.0,      # 权重参与布局
            barnesHutOptimize=True, 
            barnesHutTheta=1.2,
            jitterTolerance=0.8,          # GPT5建议：降低抖动
            multiThreaded=False
        )
        pos = fa2.forceatlas2_networkx_layout(G, weight_attr='_w4layout', iterations=3500)  # GPT5建议增加迭代
        layout_method = "ForceAtlas2(强重力5.0)"
        
    except ImportError:
        pos = nx.spring_layout(G, weight='_w4layout', seed=42, iterations=4000, k=1.0)
        layout_method = "Spring(FR)"
        logger.warning("⚠️ 建议安装fa2_modified获得更好球状效果")
    
    # GPT5关键改进：等轴"圆化"（消除长轴，让散点云更圆）
    xy = np.array([pos[n] for n in G.nodes()])
    mu = xy.mean(0)
    X = xy - mu
    sx, sy = X[:,0].std() + 1e-9, X[:,1].std() + 1e-9
    X[:,0] *= (max(sx, sy) / sx)  # x轴拉伸到和y轴一致
    X[:,1] *= (max(sx, sy) / sy)  # y轴拉伸到和x轴一致
    pos = {n: (X[i,0] + mu[0], X[i,1] + mu[1]) for i, n in enumerate(G.nodes())}
    
    logger.info(f"✅ {layout_method} + 等轴圆化完成")
    
    # ===== 2) GPT5可视化改进：更大画布+全标+防重叠 =====
    
    # 更大画布（GPT5建议5000-8000px）
    fig, ax = plt.subplots(figsize=(16, 12), facecolor='white')  # 对应约6400px
    ax.set_aspect('equal', 'box')  # GPT5建议：画布坐标比例固定1:1
    
    # ===== 用户提供的完美节点大小+标签补丁 =====
    
    # === 0) 可调参数 ===
    DPI = plt.gcf().dpi if plt.get_fignums() else 300
    DIAM_PX_MIN, DIAM_PX_MAX = 10, 34    # 节点"直径"像素范围（密图用小点，稀图可大点）
    FONT_MIN, FONT_MAX = 6.5, 12.5       # 标签字号范围
    EDGE_W_MIN, EDGE_W_MAX = 0.5, 3.0    # 线宽范围
    HALO_W = 1.2                         # 文字白描边宽度

    # === 1) 工具：把"像素直径"换成 matplotlib 需要的 points^2（面积） ===
    import matplotlib.patheffects as pe
    def diam_px_to_pts2(d_px, dpi=DPI):
        # 1 px = 72/dpi points；散点 s 的单位是 (points)^2（面积）
        d_pt = d_px * 72.0 / dpi
        r_pt = d_pt / 2.0
        return np.pi * (r_pt ** 2)

    def linmap(x, lo, hi, a, b):
        x = np.clip(x, lo, hi)
        return a + (b-a) * (x-lo) / (hi-lo + 1e-9)

    # === 2) 节点强度与"直径像素"映射 ===
    strength = dict(G.degree(weight='w'))
    svals = np.array(list(strength.values()))
    s_lo, s_hi = np.percentile(svals, 5), np.percentile(svals, 95)

    diam_px = {n: linmap(np.log1p(strength[n]),
                         np.log1p(s_lo), np.log1p(s_hi),
                         DIAM_PX_MIN, DIAM_PX_MAX) for n in G.nodes()}
    node_size_pts2 = [diam_px_to_pts2(diam_px[n]) for n in G.nodes()]

    # === 3) 节点颜色（Louvain社群） ===
    try:
        import community as community_louvain
        comm = community_louvain.best_partition(G, weight='w', random_state=42)
        n_communities = len(set(comm.values()))
    except ImportError:
        import networkx.algorithms.community as nx_comm
        communities_list = list(nx_comm.louvain_communities(G, weight='w', seed=42))
        comm = {}
        for i, community in enumerate(communities_list):
            for node in community:
                comm[node] = i
        n_communities = len(communities_list)

    # GPT5调色板
    palette = ["#66c2a5","#fc8d62","#8da0cb","#e78ac3","#a6d854","#ffd92f",
               "#a6cee3","#fb9a99","#b2df8a","#cab2d6"]

    # === 4) 边宽做分位数拉伸，给下限，避免"看不见" ===
    wvals = np.array([d['w'] for *_, d in G.edges(data=True)])
    w_lo, w_hi = np.percentile(wvals, 5), np.percentile(wvals, 95)
    edge_w = [linmap(d['w'], w_lo, w_hi, EDGE_W_MIN, EDGE_W_MAX) for *_, d in G.edges(data=True)]

    # === 5) 先画边再画点（边在下、点在上） ===
    nx.draw_networkx_edges(G, pos, width=edge_w, alpha=0.45, edge_color="#74A9FF")
    nx.draw_networkx_nodes(G, pos,
        node_size=node_size_pts2,
        node_color=[palette[comm[n] % len(palette)] for n in G.nodes()],
        edgecolors="#333333", linewidths=0.6)

    # ===== 3) GPT5标签改进：全标+白描边+防重叠 =====
    
    # 国家名映射（支持全称）
    if name_map is None:
        name_map = {}

    # === 6) 全标 + 字号跟着点走 + 白描边 + 轻度避让 ===
    texts = []
    for n, (x, y) in pos.items():
        fs = linmap(diam_px[n], DIAM_PX_MIN, DIAM_PX_MAX, FONT_MIN, FONT_MAX)
        t = plt.text(x, y, name_map.get(n, n), ha='center', va='center',
                     fontsize=fs,
                     path_effects=[pe.Stroke(linewidth=HALO_W, foreground='white'),
                                   pe.Normal()])
        texts.append(t)

    # GPT5防重叠（适度，别太强以免拖形）
    try:
        from adjustText import adjust_text
        adjust_text(texts,
            expand_points=(1.12, 1.12), expand_text=(1.04, 1.04),
            force_text=0.7, lim=300,
            arrowprops=dict(arrowstyle='-', lw=0.3, color='#999'))
        logger.info(f"🏷️ 全标+防重叠: {len(texts)}个国家")
    except ImportError:
        logger.info(f"🏷️ 全标: {len(texts)}个国家（建议安装adjustText）")

    # === 7) 压缩空白（按节点坐标自适应边界） ===
    xs, ys = zip(*[pos[n] for n in G.nodes()])
    pad_x = 0.06 * (max(xs) - min(xs) + 1e-9)
    pad_y = 0.06 * (max(ys) - min(ys) + 1e-9)
    plt.xlim(min(xs)-pad_x, max(xs)+pad_x)
    plt.ylim(min(ys)-pad_y, max(ys)+pad_y)
    plt.gca().set_aspect('equal', 'box')   # 保持"球"别被拉伸
    
    # ===== 4) 网络统计信息（英文，无标题，无右下图例） =====
    
    density = nx.density(G)
    
    # 左下角网络基本信息（英文）
    stats_text = f"Nodes: {G.number_of_nodes()} | Edges: {G.number_of_edges()} | Density: {density:.4f} | Avg Degree: {avg_degree:.2f}"
    ax.text(0.02, 0.02, stats_text, transform=ax.transAxes, fontsize=12,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9))
    
    # 右下图例已删除，改为代码注释记录方法信息
    # Layout method: {layout_method} + equal-axis circularization
    # Community detection: {n_communities} Louvain communities  
    # Edge weights: log1p transformed, power=0.6 for layout
    
    ax.axis('off')
    
    # ===== 5) 高清导出（GPT5建议） =====
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    
    # 更高DPI导出（GPT5建议5000-8000px）
    plt.savefig(output_path, dpi=400, bbox_inches='tight', 
               facecolor='white', edgecolor='none', pad_inches=0.15)
    plt.close()
    
    logger.info(f"✅ GPT5完美球状可视化: {output_path.name}")
    logger.info(f"📊 最终效果: n={G.number_of_nodes()}, m={G.number_of_edges()}, avg_deg={avg_degree:.2f}, 全标{len(texts)}国家")

def create_mst_visualization(G_full: nx.Graph, year: int) -> dict:
    """
    创建MST骨干网络可视化
    """
    logger.info("🌳 创建MST骨干网络...")
    
    # MST算法（将有向图对称化）
    if G_full.is_directed():
        # 对称化：取双向边的最大权重
        G_sym = nx.Graph()
        G_sym.add_nodes_from(G_full.nodes(data=True))
        
        edge_weights = {}
        for u, v, d in G_full.edges(data=True):
            edge_key = tuple(sorted([u, v]))
            current_weight = d.get('weight', 1.0)
            if edge_key not in edge_weights:
                edge_weights[edge_key] = 0.0
            edge_weights[edge_key] = max(edge_weights.get(edge_key, 0.0), current_weight)
        
        for (u, v), weight in edge_weights.items():
            G_sym.add_edge(u, v, weight=weight, w=np.log1p(weight))
        
        logger.info(f"   对称化: {G_full.number_of_edges()}→{G_sym.number_of_edges()}边")
    else:
        G_sym = G_full.copy()
    
    # 计算MST（最大生成树 = 负权重的最小生成树）
    G_mst_temp = G_sym.copy()
    for u, v, d in G_mst_temp.edges(data=True):
        d['neg_weight'] = -d['weight']
    
    mst_edges = nx.minimum_spanning_tree(G_mst_temp, weight='neg_weight').edges(data=True)
    
    # 构建MST
    G_mst = nx.Graph()
    G_mst.add_nodes_from(G_sym.nodes(data=True))
    for u, v, d in mst_edges:
        original_data = G_sym[u][v]
        G_mst.add_edge(u, v, **original_data)
    
    n, m = G_mst.number_of_nodes(), G_mst.number_of_edges()
    logger.info(f"   MST结果: {n}节点, {m}边")
    
    # 创建可视化（无标题，英文统计）
    output_path = Path(f"outputs/mst/TU/mst_{year}.png")
    create_gpt5_perfect_ball_visualization(
        G_mst, 
        "",  # 无标题
        output_path, 
        gamma=0.0,  # MST不使用gamma参数
        name_map=COUNTRY_NAME_MAP
    )
    
    return {'nodes': n, 'edges': m, 'avg_degree': 2*m/n if n > 0 else 0, 'output_path': str(output_path)}





# 国家代码到全称的映射（GPT5建议支持全称显示）
COUNTRY_NAME_MAP = {
    "USA": "United States", "CHN": "China", "DEU": "Germany", "GBR": "United Kingdom",
    "FRA": "France", "JPN": "Japan", "IND": "India", "RUS": "Russia",
    "SAU": "Saudi Arabia", "CAN": "Canada", "NOR": "Norway", "ARE": "UAE",
    "NLD": "Netherlands", "KOR": "South Korea", "ITA": "Italy", "ESP": "Spain",
    "DNK": "Denmark", "BEL": "Belgium", "CHE": "Switzerland", "AUT": "Austria",
    "SWE": "Sweden", "AUS": "Australia", "POL": "Poland", "MEX": "Mexico",
    "BRA": "Brazil", "ARG": "Argentina", "TUR": "Turkey", "ZAF": "South Africa",
    "IDN": "Indonesia", "THA": "Thailand", "MYS": "Malaysia", "SGP": "Singapore",
    "VNM": "Vietnam", "PHL": "Philippines", "EGY": "Egypt", "MAR": "Morocco",
    "DZA": "Algeria", "LBY": "Libya", "NGA": "Nigeria", "AGO": "Angola",
    "IRN": "Iran", "IRQ": "Iraq", "KWT": "Kuwait", "QAT": "Qatar",
    "OMN": "Oman", "BHR": "Bahrain", "JOR": "Jordan", "LBN": "Lebanon",
    "ISR": "Israel", "SYR": "Syria", "YEM": "Yemen", "AFG": "Afghanistan",
    "PAK": "Pakistan", "BGD": "Bangladesh", "LKA": "Sri Lanka", "NPL": "Nepal",
    "BTN": "Bhutan", "MDV": "Maldives", "UZB": "Uzbekistan", "KAZ": "Kazakhstan",
    "TKM": "Turkmenistan", "KGZ": "Kyrgyzstan", "TJK": "Tajikistan", "MNG": "Mongolia"
}

def create_gpt5_backbone_analysis(year: int = 2020) -> None:
    """
    按GPT5的六步流程创建"规规矩矩大球"骨干网络可视化
    
    GPT5六步流程：
    1. 读全量边（去自环；有向→无向：w_ij = x_ij + x_ji），权重可 w = log1p(w)
    2. Disparity（γ=0.20, OR） → 得到骨干 H
    3. 取最大连通分量 H = H.subgraph(GC).copy()；主图用 k-core=1（保留叶子）
    4. 布局：优先 ForceAtlas2（强重力）
    5. 标签：混合策略（全局Top-N + 每社群Top-M + 尺寸阈值 + 必标名单）+ adjustText防重叠
    6. 自检：打印 avg_deg=2m/n，确保 avg_deg≥2
    """
    
    logger.info("🚀 按GPT5六步流程开始骨干网络分析...")
    
    # 步骤1: 读全量边，构建无向加权图
    logger.info("📖 步骤1: 从全量数据构建无向图")
    Gu_full = load_full_undirected_network(year)
    if Gu_full is None:
        logger.error("❌ 无法加载全量网络数据")
        return
    
    # 步骤2: 应用温和的Disparity Filter (γ=0.20, OR规则)
    logger.info("🔍 步骤2: 应用GPT5版Disparity Filter")
    H_backbone = apply_gpt5_disparity_backbone(Gu_full, gamma=0.20)
    
    if H_backbone.number_of_edges() == 0:
        logger.error("❌ 骨干网络为空，无法继续")
        return
    
    # 步骤3: 取最大连通分量，k-core=1保留叶子
    logger.info("🔗 步骤3: 处理连通性和k-core")
    
    if not nx.is_connected(H_backbone):
        largest_cc = max(nx.connected_components(H_backbone), key=len)
        H_backbone = H_backbone.subgraph(largest_cc).copy()
        logger.info(f"   最大连通分量: {H_backbone.number_of_nodes()}节点, {H_backbone.number_of_edges()}边")
    
    # k-core=1（保留叶子节点让图"丰满"）
    H_backbone = nx.k_core(H_backbone, k=1)
    logger.info(f"   1-core后: {H_backbone.number_of_nodes()}节点, {H_backbone.number_of_edges()}边")
    
    # 步骤6: 自检平均度
    n = H_backbone.number_of_nodes()
    m = H_backbone.number_of_edges()
    avg_deg = (2 * m) / n if n > 0 else 0
    
    logger.info("📊 步骤6: 网络自检")
    logger.info(f"   n={n}, m={m}, avg_deg={avg_deg:.3f}")
    
    if avg_deg < 2.0:
        logger.warning(f"⚠️ avg_deg({avg_deg:.3f})<2，可能难以形成球状！")
        logger.warning("   建议: 增大γ值或检查数据质量")
    else:
        logger.info(f"✅ avg_deg={avg_deg:.3f}≥2，具备成球条件")
    
    # 步骤4-5: 创建GPT5完美球状可视化（强重力+全标+防重叠）
    logger.info("🎨 步骤4-5: 创建GPT5完美球状可视化")
    
    output_dir = Path("outputs/disparity_filter/TU")
    output_path = output_dir / f"df_{year}.png"
    
    create_gpt5_perfect_ball_visualization(
        G=H_backbone,
        title="",  # 无标题
        output_path=output_path,
        gamma=0.20,
        name_map=COUNTRY_NAME_MAP  # GPT5建议：支持全称显示
    )
    
    logger.info("🎉 GPT5六步流程完成!")
    logger.info(f"📊 最终网络: n={n}, m={m}, avg_deg={avg_deg:.3f}")
    logger.info(f"💾 可视化保存: {output_path}")
    
    # 返回关键统计供用户查看
    return {
        'nodes': n,
        'edges': m,
        'avg_degree': avg_deg,
        'density': nx.density(H_backbone),
        'output_path': str(output_path)
    }

def create_all_gpt5_backbones(year: int = 2020):
    """
    创建两种算法的GPT5球状可视化
    """
    print("🚀 开始创建所有GPT5球状骨干网络...")
    
    # 加载完整网络数据
    print("📖 加载完整网络数据...")
    G_full = load_full_undirected_network(year)
    if G_full is None:
        print("❌ 无法加载完整网络数据")
        return
    
    results = {}
    
    # 1. Disparity Filter
    print("\n1️⃣ === Disparity Filter ===")
    disparity_result = create_gpt5_backbone_analysis(year)
    if disparity_result:
        results['disparity_filter'] = disparity_result
        print(f"✅ Disparity Filter: n={disparity_result['nodes']}, m={disparity_result['edges']}, avg_deg={disparity_result['avg_degree']:.3f}")
    
    # 2. Maximum Spanning Tree
    print("\n2️⃣ === Maximum Spanning Tree ===")
    try:
        mst_result = create_mst_visualization(G_full, year)
        results['mst'] = mst_result
        print(f"✅ MST: n={mst_result['nodes']}, m={mst_result['edges']}, avg_deg={mst_result['avg_degree']:.3f}")
    except Exception as e:
        print(f"❌ MST失败: {e}")
    
    # 3. 已移除第三算法
    
    print("\n📊 === 所有算法完成 ===")
    for alg, result in results.items():
        ball_condition = "✅ 能成球" if result['avg_degree'] >= 2.0 else "⚠️ 难成球"
        print(f"  {alg}: avg_deg={result['avg_degree']:.3f} {ball_condition}")
    
    return results


def test_gpt5_perfect_ball():
    """测试GPT5完美球状可视化效果"""
    print("🚀 开始GPT5完美球状可视化测试...")
    
    # 加载完整网络数据
    print("📖 加载完整网络数据...")
    G_full = load_full_undirected_network(2020)
    if G_full is None:
        print("❌ 无法加载完整网络数据")
        return
    
    results = {}
    
    # 1. Disparity Filter完美球
    print("\n1️⃣ === Disparity Filter 完美球 ===")
    disparity_result = create_gpt5_backbone_analysis(2020)
    if disparity_result:
        results['disparity_filter'] = disparity_result
        print(f"✅ Disparity Filter: n={disparity_result['nodes']}, m={disparity_result['edges']}, avg_deg={disparity_result['avg_degree']:.3f}")
    
    # 2. MST完美球
    print("\n2️⃣ === MST 完美球 ===")
    try:
        mst_result = create_mst_visualization(G_full, 2020)
        results['mst'] = mst_result
        print(f"✅ MST: n={mst_result['nodes']}, m={mst_result['edges']}, avg_deg={mst_result['avg_degree']:.3f}")
    except Exception as e:
        print(f"❌ MST失败: {e}")
    
    # 总结
    print("\n📊 === GPT5完美球状可视化完成 ===")
    for alg, result in results.items():
        ball_condition = "✅ 能成球" if result['avg_degree'] >= 2.0 else "⚠️ 难成球"
        print(f"  {alg}: avg_deg={result['avg_degree']:.3f} {ball_condition}")
    
    if results:
        print("\n🎨 GPT5核心改进:")
        print("  1. ✅ 更强重力(gravity=5.0) + 等轴圆化 -> 规规矩矩大球")
        print("  2. ✅ 全标所有国家 + 白描边 + 防重叠 -> 人人有名且不糊")  
        print("  3. ✅ 更大画布(16x12英寸) + 高DPI(400) -> 高清导出")
        print("  4. ✅ 支持国家全称显示 -> 更专业")
    
    return results

def batch_generate_all_years(start_year: int = 2001, end_year: int = 2024) -> dict:
    """
    批量生成所有年份的DF和MST可视化
    """
    print(f"🚀 开始批量生成{start_year}-{end_year}年所有骨干网络可视化...")
    
    results = {}
    failed_years = []
    
    for year in range(start_year, end_year + 1):
        print(f"\n📅 处理{year}年数据...")
        year_results = {}
        
        try:
            # 1. 加载全量网络数据
            G_full = load_full_undirected_network(year)
            if G_full is None:
                print(f"❌ {year}年数据加载失败，跳过")
                failed_years.append(year)
                continue
            
            # 2. 生成Disparity Filter可视化
            print(f"   🔍 生成DF骨干网络...")
            try:
                df_result = create_gpt5_backbone_analysis(year)
                if df_result:
                    year_results['df'] = df_result
                    print(f"   ✅ DF: n={df_result['nodes']}, m={df_result['edges']}, avg_deg={df_result['avg_degree']:.2f}")
                else:
                    print(f"   ❌ DF生成失败")
            except Exception as e:
                print(f"   ❌ DF生成异常: {e}")
            
            # 3. 生成MST可视化
            print(f"   🌳 生成MST骨干网络...")
            try:
                mst_result = create_mst_visualization(G_full, year)
                if mst_result:
                    year_results['mst'] = mst_result
                    print(f"   ✅ MST: n={mst_result['nodes']}, m={mst_result['edges']}, avg_deg={mst_result['avg_degree']:.2f}")
                else:
                    print(f"   ❌ MST生成失败")
            except Exception as e:
                print(f"   ❌ MST生成异常: {e}")
            
            if year_results:
                results[year] = year_results
                print(f"   🎯 {year}年完成: {list(year_results.keys())}")
            else:
                failed_years.append(year)
                
        except Exception as e:
            print(f"❌ {year}年整体处理失败: {e}")
            failed_years.append(year)
            continue
    
    # 统计结果
    print(f"\n📊 === 批量生成完成 ===")
    print(f"成功年份: {len(results)}/{end_year-start_year+1}")
    if failed_years:
        print(f"失败年份: {failed_years}")
    
    df_count = sum(1 for yr_data in results.values() if 'df' in yr_data)
    mst_count = sum(1 for yr_data in results.values() if 'mst' in yr_data)
    print(f"DF可视化: {df_count}个")
    print(f"MST可视化: {mst_count}个")
    
    return results

if __name__ == "__main__":
    # 设置日志级别
    import logging
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    # 批量生成所有年份
    batch_generate_all_years(2001, 2024)
