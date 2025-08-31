#!/usr/bin/env python3
"""
骨干网络分析 - Gephi格式文件生成器
========================================

基于现有的gephi_style_viz.py模块，为每年每个方法生成Gephi可识别的网络文件。

支持的输出格式：
1. GEXF格式：Gephi的原生格式，包含完整的节点和边属性
2. GraphML格式：通用的图形标记语言
3. CSV格式：节点和边的分离文件

支持的算法：
- Disparity Filter (DF)
- Maximum Spanning Tree (MST)

作者：Energy Network Analysis Team
基于gephi_style_viz.py模块扩展
"""

import pandas as pd
import networkx as nx
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json

# 导入现有模块的功能
from gephi_style_viz import (
    load_full_undirected_network,
    apply_gpt5_disparity_backbone
)

logger = logging.getLogger(__name__)

# 重要国家列表（前20大经济体 + 主要能源国家）- 使用全名显示
MAJOR_COUNTRIES = {
    # G20国家（前20大经济体）
    "USA", "CHN", "JPN", "DEU", "IND", "GBR", "FRA", "ITA", "BRA", "CAN",
    "RUS", "KOR", "ESP", "AUS", "MEX", "IDN", "NLD", "SAU", "TUR", "ARG",
    # 主要能源出口国
    "NOR", "ARE", "QAT", "KWT", "IRN", "IRQ", "DZA", "LBY", "NGA", "AGO",
    "VEN", "ECU", "OMN", "BHR", "KAZ", "AZE", "TKM", "UZB", "MYS", "BRN"
}

# 国家代码到全称的映射（仅对重要国家提供全称）
COUNTRY_FULL_NAMES = {
    # G20国家
    "USA": "United States", "CHN": "China", "JPN": "Japan", "DEU": "Germany", 
    "IND": "India", "GBR": "United Kingdom", "FRA": "France", "ITA": "Italy", 
    "BRA": "Brazil", "CAN": "Canada", "RUS": "Russia", "KOR": "South Korea", 
    "ESP": "Spain", "AUS": "Australia", "MEX": "Mexico", "IDN": "Indonesia", 
    "NLD": "Netherlands", "SAU": "Saudi Arabia", "TUR": "Turkey", "ARG": "Argentina",
    
    # 主要能源国家
    "NOR": "Norway", "ARE": "UAE", "QAT": "Qatar", "KWT": "Kuwait", 
    "IRN": "Iran", "IRQ": "Iraq", "DZA": "Algeria", "LBY": "Libya", 
    "NGA": "Nigeria", "AGO": "Angola", "VEN": "Venezuela", "ECU": "Ecuador",
    "OMN": "Oman", "BHR": "Bahrain", "KAZ": "Kazakhstan", "AZE": "Azerbaijan",
    "TKM": "Turkmenistan", "UZB": "Uzbekistan", "MYS": "Malaysia", "BRN": "Brunei"
}

def get_display_name(country_code: str) -> str:
    """
    获取国家的显示名称策略：
    - 重要国家（G20 + 主要能源国）：使用全名
    - 其他国家：使用ISO三字母代码
    """
    if country_code in MAJOR_COUNTRIES:
        return COUNTRY_FULL_NAMES.get(country_code, country_code)
    else:
        return country_code  # 使用ISO三字母代码

def create_mst_network(G_full: nx.Graph) -> Optional[nx.Graph]:
    """
    创建最大生成树(MST)骨干网络
    基于gephi_style_viz.py的create_mst_visualization函数
    """
    logger.info("🌳 创建MST骨干网络...")
    
    try:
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
        
        return G_mst
        
    except Exception as e:
        logger.error(f"   创建MST网络失败: {e}")
        return None

def enhance_graph_attributes(G: nx.Graph, algorithm: str, year: int) -> nx.Graph:
    """
    为图添加Gephi可视化所需的属性
    """
    # 添加图级别属性
    G.graph['title'] = f"{algorithm.upper()} Backbone Network {year}"
    G.graph['algorithm'] = algorithm
    G.graph['year'] = year
    G.graph['creator'] = "Energy Network Analysis Team"
    
    # 增强节点属性
    for node in G.nodes():
        node_data = G.nodes[node]
        
        # 使用优化的国家名称显示策略
        display_name = get_display_name(node)
        node_data['name'] = display_name
        node_data['label'] = display_name
        node_data['country_code'] = node  # 保留原始国家代码作为额外属性
        
        # 计算节点中心性指标
        node_data['degree'] = G.degree(node)
        node_data['weighted_degree'] = G.degree(node, weight='weight')
        
        # 设置默认可视化属性
        node_data['size'] = max(5.0, min(50.0, np.sqrt(node_data['weighted_degree']) * 2))
        node_data['r'] = 0.7  # RGB红色分量
        node_data['g'] = 0.3  # RGB绿色分量  
        node_data['b'] = 0.3  # RGB蓝色分量
        node_data['x'] = np.random.uniform(-100, 100)  # 初始x坐标
        node_data['y'] = np.random.uniform(-100, 100)  # 初始y坐标
    
    # 增强边属性
    for u, v in G.edges():
        edge_data = G.edges[u, v]
        
        # 确保有权重
        if 'weight' not in edge_data:
            edge_data['weight'] = 1.0
        if 'w' not in edge_data:
            edge_data['w'] = np.log1p(edge_data['weight'])
            
        # 设置边的可视化属性
        edge_data['thickness'] = max(0.5, min(10.0, edge_data['weight'] / 1000))
        edge_data['r'] = 0.5  # 边颜色
        edge_data['g'] = 0.5
        edge_data['b'] = 0.5
        edge_data['alpha'] = 0.7
    
    return G

def save_graph_to_gephi_gexf(G: nx.Graph, base_path: Path, 
                             algorithm: str, year: int) -> Dict[str, str]:
    """
    将图保存为GEXF格式（Gephi原生格式）
    """
    if G is None or G.number_of_nodes() == 0:
        logger.warning(f"   跳过空网络: {algorithm} {year}")
        return {}
    
    results = {}
    
    # 创建算法特定的子目录
    alg_dir = base_path / algorithm
    alg_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # GEXF格式（Gephi原生格式）
        gexf_file = alg_dir / f"{algorithm}_{year}.gexf"
        nx.write_gexf(G, gexf_file)
        results['gexf'] = str(gexf_file)
        logger.info(f"   ✅ GEXF: {gexf_file.name}")
        
    except Exception as e:
        logger.error(f"   保存文件失败 {algorithm} {year}: {e}")
    
    return results

def generate_single_year_gephi_files(year: int, output_dir: Path) -> Dict[str, Dict]:
    """
    为单个年份生成所有算法的Gephi文件
    """
    logger.info(f"📅 处理{year}年数据...")
    
    results = {}
    
    # 加载完整网络数据
    G_full = load_full_undirected_network(year)
    if G_full is None:
        logger.error(f"❌ {year}年数据加载失败")
        return results
    
    logger.info(f"   原始网络: {G_full.number_of_nodes()}节点, {G_full.number_of_edges()}边")
    
    # 1. Disparity Filter
    logger.info(f"   🔍 生成Disparity Filter骨干网络...")
    try:
        G_df = apply_gpt5_disparity_backbone(G_full, gamma=0.20)
        if G_df and G_df.number_of_edges() > 0:
            # 取最大连通分量
            if not nx.is_connected(G_df):
                largest_cc = max(nx.connected_components(G_df), key=len)
                G_df = G_df.subgraph(largest_cc).copy()
            
            # 增强属性
            G_df = enhance_graph_attributes(G_df, 'disparity_filter', year)
            
            # 保存文件
            df_results = save_graph_to_gephi_gexf(G_df, output_dir, 'disparity_filter', year)
            if df_results:
                results['disparity_filter'] = df_results
                logger.info(f"   ✅ DF: {G_df.number_of_nodes()}节点, {G_df.number_of_edges()}边")
        else:
            logger.warning(f"   ❌ DF网络为空或无边")
    except Exception as e:
        logger.error(f"   ❌ DF处理失败: {e}")
    
    # 2. Maximum Spanning Tree
    logger.info(f"   🌳 生成Maximum Spanning Tree骨干网络...")
    try:
        G_mst = create_mst_network(G_full)
        if G_mst and G_mst.number_of_edges() > 0:
            # 增强属性
            G_mst = enhance_graph_attributes(G_mst, 'mst', year)
            
            # 保存文件
            mst_results = save_graph_to_gephi_gexf(G_mst, output_dir, 'mst', year)
            if mst_results:
                results['mst'] = mst_results
                logger.info(f"   ✅ MST: {G_mst.number_of_nodes()}节点, {G_mst.number_of_edges()}边")
        else:
            logger.warning(f"   ❌ MST网络为空或无边")
    except Exception as e:
        logger.error(f"   ❌ MST处理失败: {e}")
    
    return results

def batch_generate_gephi_files(start_year: int = 2001, end_year: int = 2024,
                              output_dir: Optional[Path] = None) -> Dict[int, Dict]:
    """
    批量生成所有年份的Gephi格式文件
    """
    if output_dir is None:
        output_dir = Path("outputs/gephi")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"🚀 开始批量生成{start_year}-{end_year}年Gephi文件...")
    logger.info(f"📁 输出目录: {output_dir.absolute()}")
    
    all_results = {}
    failed_years = []
    successful_files = 0
    
    for year in range(start_year, end_year + 1):
        try:
            year_results = generate_single_year_gephi_files(year, output_dir)
            if year_results:
                all_results[year] = year_results
                # 统计成功生成的文件数
                for alg_results in year_results.values():
                    successful_files += len([f for f in alg_results.values() if isinstance(f, str) and Path(f).exists()])
            else:
                failed_years.append(year)
                
        except Exception as e:
            logger.error(f"❌ {year}年整体处理失败: {e}")
            failed_years.append(year)
            continue
    
    # 生成总体统计报告
    logger.info(f"\n📊 === 批量生成完成 ===")
    logger.info(f"成功年份: {len(all_results)}/{end_year-start_year+1}")
    logger.info(f"成功文件: {successful_files}个")
    
    if failed_years:
        logger.info(f"失败年份: {failed_years}")
    
    # 统计各算法成功率
    df_count = sum(1 for yr_data in all_results.values() if 'disparity_filter' in yr_data)
    mst_count = sum(1 for yr_data in all_results.values() if 'mst' in yr_data)
    
    logger.info(f"算法统计:")
    logger.info(f"  - Disparity Filter: {df_count}年")
    logger.info(f"  - Maximum Spanning Tree: {mst_count}年")
    
    return all_results

if __name__ == "__main__":
    # 设置日志级别
    logging.basicConfig(level=logging.INFO, 
                       format='%(asctime)s - %(levelname)s: %(message)s',
                       datefmt='%H:%M:%S')
    
    # 批量生成所有年份的Gephi文件
    output_dir = Path("outputs/gephi")
    results = batch_generate_gephi_files(2001, 2024, output_dir)
    
    logger.info("🎉 Gephi文件生成完成！")
    logger.info(f"📁 输出目录: {output_dir.absolute()}")
    logger.info("💾 只保留GEXF格式文件，无额外文档")