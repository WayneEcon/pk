"""
结构性韧性分析模块

实现基于Zhao et al. (2023) R&SER的网络鲁棒性分析方法:
- 随机删点(random removal): 模拟随机坏运气
- 定向删点(targeted removal): 模拟蓄意攻击关键节点
- 关键指标: R_gcc(p), R*, p_0.5
"""

import numpy as np
import networkx as nx
import pandas as pd
from tqdm import tqdm
from typing import Dict, Tuple, Optional, Union
import logging

# 设置随机种子确保可重现
rng = np.random.default_rng(42)

class ResilienceAnalyzer:
    """网络鲁棒性分析器"""
    
    def __init__(self, random_reps: int = 200):
        self.random_reps = random_reps
        self.logger = logging.getLogger(__name__)
        
    def build_graph_from_trade(self, data: Union[pd.DataFrame, nx.DiGraph], 
                              source: str = 'exporter', 
                              target: str = 'importer', 
                              weight: str = 'value_usd') -> Tuple[nx.DiGraph, nx.Graph]:
        """
        从贸易数据构建网络图
        
        Args:
            data: 输入数据，可以是DataFrame或已构建的DiGraph
            source, target, weight: 当输入为DataFrame时的列名
        
        Returns:
            Tuple[nx.DiGraph, nx.Graph]: 有向图(权重排序用), 无向图(连通性分析用)
        """
        if isinstance(data, nx.DiGraph):
            # 如果已经是DiGraph，直接使用
            Gd = data.copy()
            Gu = Gd.to_undirected()
            self.logger.info(f"使用已构建网络: {len(Gd.nodes())} 节点, {len(Gd.edges())} 边")
            return Gd, Gu
        
        # 从DataFrame构建网络
        df_year = data
        Gd = nx.DiGraph()
        
        # 检测并处理列名映射
        
        # 如果DataFrame使用标准列名，进行映射
        if 'source' in df_year.columns and source == 'exporter':
            source = 'source'
        if 'target' in df_year.columns and target == 'importer':
            target = 'target'
        if 'weight' in df_year.columns and weight == 'value_usd':
            weight = 'weight'
        
        for _, row in df_year.iterrows():
            i, j = row[source], row[target]
            w = float(row[weight])
            
            if w <= 0 or i == j:
                continue
                
            if Gd.has_edge(i, j):
                Gd[i][j]['weight'] += w
            else:
                Gd.add_edge(i, j, weight=w)
        
        # 无向图用于弱连通分量分析
        Gu = Gd.to_undirected()
        
        self.logger.info(f"从DataFrame构建网络: {len(Gd.nodes())} 节点, {len(Gd.edges())} 边")
        
        return Gd, Gu
    
    def node_strength(self, Gd: nx.DiGraph) -> Dict[str, float]:
        """
        计算节点强度(进出口总额)
        
        s_i = Σ_j (w_ij + w_ji)
        """
        strength = {}
        for node in Gd.nodes():
            # 出口总额
            w_out = sum(d.get('weight', 0.0) for _, _, d in Gd.out_edges(node, data=True))
            # 进口总额 
            w_in = sum(d.get('weight', 0.0) for _, _, d in Gd.in_edges(node, data=True))
            strength[node] = w_in + w_out
            
        return strength
    
    def node_degree(self, Gu: nx.Graph) -> Dict[str, int]:
        """计算节点度数(无权重)"""
        return dict(Gu.degree())

    def node_pagerank(self, Gd: nx.DiGraph, alpha: float = 0.85) -> Dict[str, float]:
        """
        计算节点 PageRank（基于有向加权图）

        Args:
            Gd: 有向加权图（边属性 'weight'）
            alpha: 阻尼系数
        Returns:
            Dict[node, pagerank]
        """
        if Gd.number_of_nodes() == 0:
            return {}
        try:
            pr = nx.pagerank(Gd, alpha=alpha, weight='weight')
        except Exception:
            # 退化为无权重 PageRank
            pr = nx.pagerank(Gd, alpha=alpha)
        return pr
    
    def rgcc_curve_random(self, Gu: nx.Graph, p_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        随机删点的鲁棒性曲线
        
        Returns:
            Tuple[mean, p05, p95]: 均值和90%置信区间
        """
        nodes = list(Gu.nodes())
        N = len(nodes)
        
        if N == 0:
            return np.zeros_like(p_grid), np.zeros_like(p_grid), np.zeros_like(p_grid)
        
        curves = []
        
        for rep in tqdm(range(self.random_reps), desc="随机删点重复"):
            # 随机打乱节点顺序
            order = list(nodes)
            rng.shuffle(order)
            
            rgcc = []
            for p in p_grid:
                k = int(np.floor(p * N))
                removed = set(order[:k])
                
                # 构建删点后的子图
                remaining_nodes = [v for v in nodes if v not in removed]
                H = Gu.subgraph(remaining_nodes)
                
                # 计算最大连通分量大小
                if H.number_of_nodes() > 0:
                    connected_components = list(nx.connected_components(H))
                    gcc_size = len(max(connected_components, key=len))
                else:
                    gcc_size = 0
                
                # 标准化到原始网络大小
                rgcc.append(gcc_size / N)
            
            curves.append(rgcc)
        
        curves = np.array(curves)
        mean = curves.mean(axis=0)
        p05 = np.quantile(curves, 0.05, axis=0)
        p95 = np.quantile(curves, 0.95, axis=0)
        
        return mean, p05, p95
    
    def rgcc_curve_targeted(self, Gu: nx.Graph, ranking: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
        """
        定向删点的鲁棒性曲线(按重要性从高到低删除)
        
        Args:
            ranking: 节点重要性排序字典(值越大越重要)
        """
        nodes = list(Gu.nodes())
        N = len(nodes)
        
        if N == 0:
            return np.array([]), np.array([])
        
        # 按重要性降序排列
        ranked_nodes = sorted(nodes, key=lambda x: ranking.get(x, 0), reverse=True)
        
        p_vals, rgcc_vals = [], []
        
        # 按5%步长删点
        for k in range(0, N + 1, max(1, N // 20)):
            p = k / N
            removed = set(ranked_nodes[:k])
            
            # 构建删点后的子图
            remaining_nodes = [v for v in nodes if v not in removed]
            H = Gu.subgraph(remaining_nodes)
            
            # 计算最大连通分量大小
            if H.number_of_nodes() > 0:
                connected_components = list(nx.connected_components(H))
                gcc_size = len(max(connected_components, key=len))
            else:
                gcc_size = 0
            
            p_vals.append(p)
            rgcc_vals.append(gcc_size / N)
        
        return np.array(p_vals), np.array(rgcc_vals)
    
    def calculate_metrics(self, p_grid: np.ndarray, rgcc_curve: np.ndarray) -> Dict[str, float]:
        """
        计算鲁棒性指标
        
        - R*: 曲线下面积 (鲁棒性指数)
        - p_0.5: 半崩阈值 (网络剩余50%时的删点比例)
        """
        # 曲线下面积 (梯形积分)
        R_star = float(np.trapz(rgcc_curve, p_grid))
        
        # 半崩阈值 (线性插值)
        p_half = self._find_threshold(p_grid, rgcc_curve, threshold=0.5)
        
        return {
            'R_star': R_star,
            'p_0.5': p_half
        }
    
    def _find_threshold(self, p_grid: np.ndarray, rgcc_curve: np.ndarray, threshold: float = 0.5) -> float:
        """寻找指定阈值对应的p值(线性插值)"""
        for i in range(1, len(rgcc_curve)):
            if rgcc_curve[i] <= threshold:
                # 线性插值
                p1, p0 = p_grid[i], p_grid[i-1]
                y1, y0 = rgcc_curve[i], rgcc_curve[i-1]
                
                if y0 == y1:
                    return p1
                
                p_thresh = p0 + (threshold - y0) * (p1 - p0) / (y1 - y0)
                return float(p_thresh)
        
        return 1.0  # 如果未找到阈值点，返回1.0
    
    def analyze_year(self, data: Union[pd.DataFrame, nx.DiGraph], year: int, 
                    p_grid: Optional[np.ndarray] = None) -> Dict:
        """
        对单年数据进行完整的鲁棒性分析
        """
        if p_grid is None:
            p_grid = np.linspace(0, 1, 21)  # 步长0.05
        
        self.logger.info(f"开始分析 {year} 年网络鲁棒性")
        
        # 构建网络
        Gd, Gu = self.build_graph_from_trade(data)
        
        if len(Gu.nodes()) == 0:
            self.logger.warning(f"{year}年网络为空")
            return self._empty_result(year)
        
        # 计算节点重要性
        strength_ranking = self.node_strength(Gd)
        degree_ranking = self.node_degree(Gu)
        pagerank_ranking = self.node_pagerank(Gd)
        
        # 随机删点分析
        rgcc_random_mean, rgcc_random_p05, rgcc_random_p95 = self.rgcc_curve_random(Gu, p_grid)
        
        # 定向删点分析 (按强度排序)
        p_targeted_strength, rgcc_targeted_strength = self.rgcc_curve_targeted(Gu, strength_ranking)

        # 定向删点分析 (按 PageRank 排序 - 新默认)
        p_targeted_pagerank, rgcc_targeted_pagerank = self.rgcc_curve_targeted(Gu, pagerank_ranking)
        
        # 定向删点分析 (按度数排序, 鲁棒性检查)
        p_targeted_degree, rgcc_targeted_degree = self.rgcc_curve_targeted(Gu, degree_ranking)
        
        # 插值定向删点曲线到统一网格
        rgcc_targeted_strength_interp = np.interp(p_grid, p_targeted_strength, rgcc_targeted_strength)
        rgcc_targeted_degree_interp = np.interp(p_grid, p_targeted_degree, rgcc_targeted_degree)
        rgcc_targeted_pagerank_interp = np.interp(p_grid, p_targeted_pagerank, rgcc_targeted_pagerank)
        
        # 计算指标
        metrics_random = self.calculate_metrics(p_grid, rgcc_random_mean)
        metrics_targeted_strength = self.calculate_metrics(p_grid, rgcc_targeted_strength_interp)
        metrics_targeted_degree = self.calculate_metrics(p_grid, rgcc_targeted_degree_interp)
        metrics_targeted_pagerank = self.calculate_metrics(p_grid, rgcc_targeted_pagerank_interp)
        
        # 生成关键节点排名
        top_nodes_strength = sorted(strength_ranking.items(), key=lambda x: x[1], reverse=True)[:10]
        top_nodes_degree = sorted(degree_ranking.items(), key=lambda x: x[1], reverse=True)[:10]
        top_nodes_pagerank = sorted(pagerank_ranking.items(), key=lambda x: x[1], reverse=True)[:10]
        
        result = {
            'year': year,
            'network_stats': {
                'nodes': len(Gu.nodes()),
                'edges': len(Gu.edges()),
                'connected_components': nx.number_connected_components(Gu),
                'largest_cc_size': len(max(nx.connected_components(Gu), key=len))
            },
            'curves': {
                'p_grid': p_grid,
                'random': {
                    'mean': rgcc_random_mean,
                    'p05': rgcc_random_p05,
                    'p95': rgcc_random_p95
                },
                'targeted_strength': {
                    'p': p_targeted_strength,
                    'rgcc': rgcc_targeted_strength
                },
                'targeted_degree': {
                    'p': p_targeted_degree,
                    'rgcc': rgcc_targeted_degree
                },
                'targeted_pagerank': {
                    'p': p_targeted_pagerank,
                    'rgcc': rgcc_targeted_pagerank
                }
            },
            'metrics': {
                'random': metrics_random,
                'targeted_strength': metrics_targeted_strength,
                'targeted_degree': metrics_targeted_degree,
                'targeted_pagerank': metrics_targeted_pagerank
            },
            'rankings': {
                'top_strength': top_nodes_strength,
                'top_degree': top_nodes_degree,
                'top_pagerank': top_nodes_pagerank
            }
        }
        
        self.logger.info(
            f"完成 {year} 年分析: 随机R*={metrics_random['R_star']:.3f}, "
            f"定向(PageRank)R*={metrics_targeted_pagerank['R_star']:.3f}"
        )
        
        return result
    
    def _empty_result(self, year: int) -> Dict:
        """空网络的默认结果"""
        return {
            'year': year,
            'network_stats': {'nodes': 0, 'edges': 0, 'connected_components': 0, 'largest_cc_size': 0},
            'curves': {'p_grid': np.array([]), 'random': {}, 'targeted_strength': {}, 'targeted_degree': {}},
            'metrics': {'random': {'R_star': 0, 'p_0.5': 0}, 
                       'targeted_strength': {'R_star': 0, 'p_0.5': 0},
                       'targeted_degree': {'R_star': 0, 'p_0.5': 0}},
            'rankings': {'top_strength': [], 'top_degree': []}
        }


def load_trade_data(networks_path: str) -> Dict[int, pd.DataFrame]:
    """
    加载年度网络数据
    
    Args:
        networks_path: 网络数据路径 (如 annual_networks_2001_2024.pkl)
    
    Returns:
        Dict[int, pd.DataFrame]: 年份到贸易数据的映射
    """
    import pickle
    
    with open(networks_path, 'rb') as f:
        networks_data = pickle.load(f)
    
    return networks_data


# 示例使用
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # 加载数据
    networks_path = "../02_network_construction/outputs/networks/annual_networks_2001_2024.pkl"
    trade_data = load_trade_data(networks_path)
    
    # 初始化分析器
    analyzer = ResilienceAnalyzer(random_reps=50)  # 测试用较小重复数
    
    # 分析2019年
    if 2019 in trade_data:
        result = analyzer.analyze_year(trade_data[2019], 2019)
        print(f"2019年鲁棒性分析完成:")
        print(f"  随机删点 R* = {result['metrics']['random']['R_star']:.3f}")
        print(f"  定向删点 R* = {result['metrics']['targeted_strength']['R_star']:.3f}")
        print(f"  网络节点数: {result['network_stats']['nodes']}")
