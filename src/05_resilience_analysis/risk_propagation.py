"""
风险传导分析模块

实现线性阈值模型(Linear Threshold Model)下的级联失效分析:
- 阈值规则: 进口缺口超过容忍度时节点失效
- 传导机制: 失效节点停止供应，冲击沿贸易链传播  
- 关键指标: 雪崩规模(A)、传播深度(T)、失供量
"""

import numpy as np
import networkx as nx
import pandas as pd
from typing import Dict, List, Set, Tuple, Optional, Union
import logging
from copy import deepcopy

class RiskPropagationAnalyzer:
    """风险传导分析器 - 基于线性阈值模型"""
    
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.logger = logging.getLogger(__name__)
        
    def build_trade_network(self, data: Union[pd.DataFrame, nx.DiGraph],
                          source: str = 'exporter',
                          target: str = 'importer', 
                          weight: str = 'value_usd') -> nx.DiGraph:
        """构建有向贸易网络"""
        if isinstance(data, nx.DiGraph):
            # 如果已经是DiGraph，直接返回副本
            return data.copy()
        
        # 从DataFrame构建网络
        df_trade = data
        G = nx.DiGraph()
        
        # 检测并处理列名映射
        if 'source' in df_trade.columns and source == 'exporter':
            source = 'source'
        if 'target' in df_trade.columns and target == 'importer':
            target = 'target'
        if 'weight' in df_trade.columns and weight == 'value_usd':
            weight = 'weight'
        
        for _, row in df_trade.iterrows():
            i, j = row[source], row[target]
            w = float(row[weight])
            
            if w <= 0 or i == j:
                continue
                
            if G.has_edge(i, j):
                G[i][j]['weight'] += w
            else:
                G.add_edge(i, j, weight=w)
        
        return G
    
    def calculate_node_thresholds(self, G: nx.DiGraph, 
                                alpha: Union[float, Dict[str, float]] = 0.3) -> Dict[str, float]:
        """
        计算节点风险容忍阈值
        
        Args:
            alpha: 风险容忍度参数
                  - 如为float: 所有节点使用相同阈值  
                  - 如为dict: 节点特异性阈值
        
        Returns:
            Dict[str, float]: 节点 -> 阈值映射
        """
        node_thresholds = {}
        
        for node in G.nodes():
            # 计算节点总进口量
            total_imports = sum(d['weight'] for _, _, d in G.in_edges(node, data=True))
            
            if isinstance(alpha, dict):
                node_alpha = alpha.get(node, 0.3)
            else:
                node_alpha = alpha
            
            # 修复：对于零进口节点，设阈值为无穷大，避免异常失效
            if total_imports == 0:
                node_thresholds[node] = float('inf')  # 零进口节点不受供应冲击影响
            else:
                # 阈值 = alpha * 总进口量
                node_thresholds[node] = node_alpha * total_imports
        
        return node_thresholds
    
    def simulate_cascade(self, G: nx.DiGraph, 
                        initial_shocks: Union[List[str], Dict[str, float]],
                        thresholds: Dict[str, float],
                        max_iterations: int = 50) -> Dict:
        """
        模拟级联失效过程
        
        Args:
            G: 贸易网络
            initial_shocks: 初始冲击
                - List[str]: 初始失效节点列表
                - Dict[str, float]: 节点 -> 冲击强度映射
            thresholds: 节点阈值字典
            max_iterations: 最大迭代轮次
        
        Returns:
            Dict: 级联失效结果
        """
        # 初始化节点状态
        node_status = {node: 'active' for node in G.nodes()}  # 'active', 'failed'
        cascade_sequence = []
        
        # 处理初始冲击
        if isinstance(initial_shocks, list):
            # 节点直接失效
            failed_nodes = set(initial_shocks)
            for node in failed_nodes:
                if node in node_status:
                    node_status[node] = 'failed'
        else:
            # 基于冲击强度的概率失效
            failed_nodes = set()
            for node, shock_intensity in initial_shocks.items():
                if node in G.nodes():
                    # 简单规则: 冲击强度超过阈值则失效
                    if shock_intensity >= thresholds.get(node, 0):
                        node_status[node] = 'failed'
                        failed_nodes.add(node)
        
        cascade_sequence.append({
            'iteration': 0,
            'newly_failed': list(failed_nodes),
            'total_failed': len(failed_nodes),
            'active_nodes': len(G.nodes()) - len(failed_nodes)
        })
        
        # 级联传播
        for iteration in range(1, max_iterations + 1):
            newly_failed = set()
            
            # 检查每个活跃节点是否会失效
            for node in G.nodes():
                if node_status[node] == 'active':
                    # 计算来自失效节点的进口损失
                    import_loss = 0
                    for pred in G.predecessors(node):
                        if node_status[pred] == 'failed':
                            import_loss += G[pred][node]['weight']
                    
                    # 判断是否超过阈值
                    if import_loss >= thresholds.get(node, 0):
                        newly_failed.add(node)
                        node_status[node] = 'failed'
            
            # 记录本轮结果
            total_failed = sum(1 for status in node_status.values() if status == 'failed')
            cascade_sequence.append({
                'iteration': iteration,
                'newly_failed': list(newly_failed),
                'total_failed': total_failed,
                'active_nodes': len(G.nodes()) - total_failed
            })
            
            # 如果没有新的失效节点，停止迭代
            if len(newly_failed) == 0:
                break
        
        # 计算级联指标
        total_failed = sum(1 for status in node_status.values() if status == 'failed')
        avalanche_size = total_failed / len(G.nodes())  # 雪崩规模 (归一化)
        propagation_depth = len(cascade_sequence) - 1   # 传播深度
        
        # 计算失供量
        total_supply_loss = 0
        for node in G.nodes():
            if node_status[node] == 'failed':
                # 该节点的总出口量
                node_exports = sum(d['weight'] for _, _, d in G.out_edges(node, data=True))
                total_supply_loss += node_exports
        
        return {
            'cascade_sequence': cascade_sequence,
            'final_status': node_status,
            'metrics': {
                'avalanche_size': avalanche_size,
                'propagation_depth': propagation_depth,
                'total_failed_nodes': total_failed,
                'supply_loss': total_supply_loss,
                'failed_node_ratio': avalanche_size
            },
            'failed_nodes': [node for node, status in node_status.items() if status == 'failed']
        }
    
    def grid_search_analysis(self, G: nx.DiGraph,
                           shock_sources: List[str],
                           alpha_range: List[float] = None,
                           shock_types: List[str] = None) -> pd.DataFrame:
        """
        网格搜索分析: 不同冲击源 × 不同阈值参数的组合分析
        
        Args:
            G: 贸易网络
            shock_sources: 冲击源节点列表
            alpha_range: 阈值参数范围
            shock_types: 冲击类型 ['node_failure', 'edge_disruption']
        
        Returns:
            pd.DataFrame: 网格搜索结果
        """
        if alpha_range is None:
            alpha_range = np.arange(0.1, 0.8, 0.1)
        
        if shock_types is None:
            shock_types = ['node_failure']
        
        results = []
        
        for alpha in alpha_range:
            # 计算该alpha下的节点阈值
            thresholds = self.calculate_node_thresholds(G, alpha)
            
            for shock_source in shock_sources:
                for shock_type in shock_types:
                    try:
                        if shock_type == 'node_failure':
                            # 节点直接失效
                            initial_shocks = [shock_source]
                        elif shock_type == 'edge_disruption':
                            # 边中断: 移除该节点的所有出边
                            # 这里简化为节点失效处理
                            initial_shocks = [shock_source]
                        
                        # 运行级联模拟
                        cascade_result = self.simulate_cascade(G, initial_shocks, thresholds)
                        
                        # 记录结果
                        result_row = {
                            'alpha': alpha,
                            'shock_source': shock_source,
                            'shock_type': shock_type,
                            'avalanche_size': cascade_result['metrics']['avalanche_size'],
                            'propagation_depth': cascade_result['metrics']['propagation_depth'],
                            'total_failed_nodes': cascade_result['metrics']['total_failed_nodes'],
                            'supply_loss': cascade_result['metrics']['supply_loss'],
                            'failed_nodes_count': len(cascade_result['failed_nodes'])
                        }
                        results.append(result_row)
                        
                    except Exception as e:
                        self.logger.warning(f"模拟失败 alpha={alpha}, source={shock_source}: {e}")
        
        return pd.DataFrame(results)
    
    def identify_critical_nodes(self, G: nx.DiGraph, 
                              alpha: float = 0.3,
                              metric: str = 'avalanche_size') -> List[Tuple[str, float]]:
        """
        识别关键节点: 基于级联失效影响排序
        
        Args:
            metric: 排序指标 ['avalanche_size', 'propagation_depth', 'supply_loss']
        
        Returns:
            List[Tuple[str, float]]: (节点, 指标值) 按重要性降序排列
        """
        thresholds = self.calculate_node_thresholds(G, alpha)
        node_impacts = []
        
        for node in G.nodes():
            try:
                cascade_result = self.simulate_cascade(G, [node], thresholds)
                impact_value = cascade_result['metrics'][metric]
                node_impacts.append((node, impact_value))
            except Exception as e:
                self.logger.warning(f"节点{node}分析失败: {e}")
                node_impacts.append((node, 0.0))
        
        # 按影响从大到小排序
        node_impacts.sort(key=lambda x: x[1], reverse=True)
        
        return node_impacts
    
    def analyze_year(self, data: Union[pd.DataFrame, nx.DiGraph], year: int,
                    alpha_range: List[float] = None,
                    top_k_sources: int = 15) -> Dict:
        """
        对单年数据进行完整的风险传导分析（默认取前15个冲击源）
        """
        self.logger.info(f"开始风险传导分析: {year}年")
        
        # 构建网络
        G = self.build_trade_network(data)
        
        if len(G.nodes()) == 0:
            return self._empty_result(year)
        
        if alpha_range is None:
            alpha_range = [0.1, 0.2, 0.3, 0.4, 0.5]
        
        # 基于 PageRank 识别潜在冲击源（优先使用），如失败则退回强度排序
        shock_sources: List[str]
        try:
            pr = nx.pagerank(G, alpha=0.85, weight='weight') if G.number_of_nodes() > 0 else {}
            top_sources = sorted(pr.items(), key=lambda x: x[1], reverse=True)[:top_k_sources]
            shock_sources = [node for node, _ in top_sources]
        except Exception:
            node_strength = {}
            for node in G.nodes():
                out_strength = sum(d['weight'] for _, _, d in G.out_edges(node, data=True))
                in_strength = sum(d['weight'] for _, _, d in G.in_edges(node, data=True))
                node_strength[node] = out_strength + in_strength
            top_sources = sorted(node_strength.items(), key=lambda x: x[1], reverse=True)[:top_k_sources]
            shock_sources = [node for node, _ in top_sources]
        
        # 网格搜索分析
        grid_results = self.grid_search_analysis(G, shock_sources, alpha_range)
        
        # 关键节点识别 (使用中等阈值)
        mid_alpha = alpha_range[len(alpha_range)//2]
        critical_nodes = self.identify_critical_nodes(G, mid_alpha)
        
        # 网络基本统计
        network_stats = {
            'nodes': len(G.nodes()),
            'edges': len(G.edges()),
            'total_trade_volume': sum(d['weight'] for _, _, d in G.edges(data=True))
        }
        
        result = {
            'year': year,
            'network_stats': network_stats,
            'grid_results': grid_results,
            'critical_nodes': critical_nodes[:20],  # 前20个关键节点
            'shock_sources': shock_sources,
            'alpha_range': alpha_range,
            'summary_stats': {
                'max_avalanche_size': grid_results['avalanche_size'].max(),
                'mean_avalanche_size': grid_results['avalanche_size'].mean(),
                'max_propagation_depth': int(grid_results['propagation_depth'].max()),
                'mean_propagation_depth': grid_results['propagation_depth'].mean()
            }
        }
        
        self.logger.info(f"完成{year}年风险传导分析: "
                        f"最大雪崩规模={result['summary_stats']['max_avalanche_size']:.3f}, "
                        f"最大传播深度={result['summary_stats']['max_propagation_depth']}")
        
        return result
    
    def _empty_result(self, year: int) -> Dict:
        """空网络的默认结果"""
        return {
            'year': year,
            'network_stats': {'nodes': 0, 'edges': 0, 'total_trade_volume': 0},
            'grid_results': pd.DataFrame(),
            'critical_nodes': [],
            'shock_sources': [],
            'alpha_range': [],
            'summary_stats': {'max_avalanche_size': 0, 'mean_avalanche_size': 0, 
                             'max_propagation_depth': 0, 'mean_propagation_depth': 0}
        }


# 示例使用
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # 测试数据
    test_data = pd.DataFrame({
        'exporter': ['A', 'B', 'C', 'A', 'B'],
        'importer': ['B', 'C', 'A', 'C', 'A'], 
        'value_usd': [100, 200, 150, 80, 120]
    })
    
    # 初始化分析器
    analyzer = RiskPropagationAnalyzer()
    
    # 分析测试
    result = analyzer.analyze_year(test_data, 2023, alpha_range=[0.2, 0.3, 0.4], top_k_sources=3)
    
    print(f"测试完成:")
    print(f"网络规模: {result['network_stats']['nodes']}节点, {result['network_stats']['edges']}边")
    print(f"最大雪崩规模: {result['summary_stats']['max_avalanche_size']:.3f}")
    print(f"关键节点: {[node for node, _ in result['critical_nodes'][:3]]}")
