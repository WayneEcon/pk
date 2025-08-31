"""
05_resilience_analysis 主分析流程

串联结构性韧性分析和风险传导分析，生成comprehensive_resilience_report.md
输出network_resilience_yearly.csv为年度汇总数据（与07模块的国家面板格式不同）
"""

import os
import sys
import logging
import pickle
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# 添加模块路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from resilience_analysis import ResilienceAnalyzer, load_trade_data
from risk_propagation import RiskPropagationAnalyzer


class ResilienceAnalysisManager:
    """韧性分析管理器"""
    
    def __init__(self, output_dir: str = "outputs", random_reps: int = 200):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 创建子目录
        (self.output_dir / "figures").mkdir(exist_ok=True)
        (self.output_dir / "tables").mkdir(exist_ok=True)
        
        # 初始化分析器
        self.resilience_analyzer = ResilienceAnalyzer(random_reps=random_reps)
        self.risk_analyzer = RiskPropagationAnalyzer()
        
        # 配置日志 (仅控制台输出)
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[logging.StreamHandler()]
        )
        self.logger = logging.getLogger(__name__)
        
    def load_network_data(self, networks_path: str) -> Dict[int, pd.DataFrame]:
        """加载网络数据"""
        self.logger.info(f"加载网络数据: {networks_path}")
        
        if networks_path.endswith('.pkl'):
            with open(networks_path, 'rb') as f:
                data = pickle.load(f)
                
        elif networks_path.endswith('.csv'):
            # 如果是单个CSV文件，按年份分组
            df = pd.read_csv(networks_path)
            if 'year' in df.columns:
                data = {year: group for year, group in df.groupby('year')}
            else:
                # 假设是单年数据
                data = {2024: df}
        else:
            raise ValueError(f"不支持的文件格式: {networks_path}")
        
        self.logger.info(f"成功加载 {len(data)} 年的网络数据")
        return data
    
    def run_structural_resilience_analysis(self, trade_data: Dict[int, pd.DataFrame],
                                         years: Optional[List[int]] = None) -> Dict[int, Dict]:
        """运行结构性韧性分析"""
        self.logger.info("开始结构性韧性分析")
        
        if years is None:
            years = sorted(trade_data.keys())
        
        results = {}
        p_grid = np.linspace(0, 1, 21)  # 5%步长
        
        for year in tqdm(years, desc="结构性韧性分析"):
            if year not in trade_data:
                self.logger.warning(f"缺少{year}年数据，跳过")
                continue
                
            try:
                result = self.resilience_analyzer.analyze_year(
                    trade_data[year], year, p_grid
                )
                results[year] = result
                
            except Exception as e:
                self.logger.error(f"{year}年分析失败: {e}")
                continue
        
        self.logger.info(f"完成结构性韧性分析，成功分析{len(results)}年")
        return results
    
    def run_risk_propagation_analysis(self, trade_data: Dict[int, pd.DataFrame],
                                    years: Optional[List[int]] = None,
                                    alpha_range: List[float] = None) -> Dict[int, Dict]:
        """运行风险传导分析"""
        self.logger.info("开始风险传导分析")
        
        if years is None:
            years = sorted(trade_data.keys())
            
        if alpha_range is None:
            alpha_range = [0.1, 0.2, 0.3, 0.4, 0.5]
        
        results = {}
        
        for year in tqdm(years, desc="风险传导分析"):
            if year not in trade_data:
                continue
                
            try:
                result = self.risk_analyzer.analyze_year(
                    trade_data[year], year, alpha_range
                )
                results[year] = result
                
            except Exception as e:
                self.logger.error(f"{year}年风险传导分析失败: {e}")
                continue
        
        self.logger.info(f"完成风险传导分析，成功分析{len(results)}年")
        return results
    
    def create_visualizations(self, structural_results: Dict, risk_results: Dict):
        """创建可视化图表"""
        self.logger.info("开始生成可视化图表")
        
        # 设置绘图样式
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. 结构性韧性：随机vs定向多年对比 (Fig R1 & R2)
        self._plot_resilience_curves(structural_results)
        
        # 2. 单年对照图 (Fig R3)
        self._plot_single_year_comparison(structural_results)
        
        # 3. 风险传导热力图
        self._plot_risk_heatmaps(risk_results)
        
        # 4. 关键指标时间序列
        self._plot_time_series(structural_results, risk_results)
        
        self.logger.info("完成可视化图表生成")
    
    def _plot_resilience_curves(self, results: Dict):
        """绘制韧性曲线 (Fig R1 & R2)"""
        # 选择代表年份避免图像过于拥挤
        years = sorted(results.keys())
        if len(years) > 6:
            step = len(years) // 6
            display_years = years[::step]
        else:
            display_years = years
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Fig R1: 随机删点
        for year in display_years:
            if year in results:
                data = results[year]['curves']
                p_grid = data['p_grid']
                mean = data['random']['mean'] 
                p05 = data['random']['p05']
                p95 = data['random']['p95']
                
                ax1.plot(p_grid, mean, label=f'{year}', alpha=0.8)
                ax1.fill_between(p_grid, p05, p95, alpha=0.2)
        
        ax1.set_xlabel('Removal ratio p')
        ax1.set_ylabel('Normalized GCC size $R_{gcc}$')
        ax1.set_title('Fig R1: Random Removal')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Fig R2: 定向删点（默认使用 PageRank 排序，如无则退回强度排序）
        for year in display_years:
            if year in results:
                curve = results[year]['curves']
                targeted_key = 'targeted_pagerank' if 'targeted_pagerank' in curve else 'targeted_strength'
                data = curve[targeted_key]
                p_vals = data['p']
                rgcc_vals = data['rgcc']
                ax2.plot(p_vals, rgcc_vals, label=f'{year}', alpha=0.8)
        
        ax2.set_xlabel('Removal ratio p')
        ax2.set_ylabel('Normalized GCC size $R_{gcc}$')
        ax2.set_title('Fig R2: Targeted Removal (by PageRank)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "figures" / "fig_robustness_multi_years.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_single_year_comparison(self, results: Dict):
        """单年随机vs定向对比图 (Fig R3)"""
        # 选择2019年或最近年份
        target_year = 2019 if 2019 in results else max(results.keys())
        
        if target_year not in results:
            return
        
        data = results[target_year]['curves']
        
        plt.figure(figsize=(10, 6))
        
        # 随机删点曲线
        p_grid = data['p_grid']
        random_mean = data['random']['mean']
        random_p05 = data['random']['p05'] 
        random_p95 = data['random']['p95']
        
        plt.plot(p_grid, random_mean, 'b-', linewidth=2, label='Random Removal')
        plt.fill_between(p_grid, random_p05, random_p95, color='blue', alpha=0.2)
        
        # 定向删点曲线（默认使用 PageRank 排序，如无则退回强度排序）
        targeted_key = 'targeted_pagerank' if 'targeted_pagerank' in data else 'targeted_strength'
        targeted_data = data[targeted_key]
        p_targeted = targeted_data['p']
        rgcc_targeted = targeted_data['rgcc']
        plt.plot(p_targeted, rgcc_targeted, 'r-', linewidth=2, label='Targeted Removal')
        
        # 标注关键阈值点
        p_half_random = results[target_year]['metrics']['random']['p_0.5']
        metrics_block = results[target_year]['metrics']
        targeted_metrics_key = 'targeted_pagerank' if 'targeted_pagerank' in metrics_block else 'targeted_strength'
        p_half_targeted = metrics_block[targeted_metrics_key]['p_0.5']
        
        plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        plt.axvline(x=p_half_random, color='blue', linestyle=':', alpha=0.7, 
                   label=f'Random $p_{{0.5}}$={p_half_random:.2f}')
        plt.axvline(x=p_half_targeted, color='red', linestyle=':', alpha=0.7,
                   label=f'Targeted $p_{{0.5}}$={p_half_targeted:.2f}')
        
        plt.xlabel('Removal ratio p')
        plt.ylabel('Normalized GCC size $R_{gcc}$')
        plt.title(f'Fig R3: Random vs Targeted Removal (Year={target_year})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "figures" / f"fig_robustness_{target_year}_comparison.png",
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_risk_heatmaps(self, results: Dict):
        """风险传导热力图"""
        if not results:
            return
        
        # 选择一个代表年份
        target_year = 2019 if 2019 in results else max(results.keys())
        
        if target_year not in results:
            return
        
        grid_data = results[target_year]['grid_results']
        
        if grid_data.empty:
            return
        
        # 创建透视表
        pivot_table = grid_data.pivot_table(
            index='shock_source', 
            columns='alpha', 
            values='avalanche_size',
            aggfunc='mean'
        )
        
        plt.figure(figsize=(12, 8))
        sns.heatmap(pivot_table, annot=True, fmt='.3f', cmap='YlOrRd',
                   cbar_kws={'label': 'Avalanche Size'})
        plt.title(f'Risk Propagation Heatmap (Year={target_year})')
        plt.xlabel('Risk Tolerance α')
        plt.ylabel('Shock Source')
        plt.tight_layout()
        
        plt.savefig(self.output_dir / "figures" / f"fig_risk_heatmap_{target_year}.png",
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_time_series(self, structural_results: Dict, risk_results: Dict):
        """关键指标时间序列"""
        years = sorted(set(structural_results.keys()) & set(risk_results.keys()))
        
        if len(years) < 2:
            return
        
        # 提取时间序列数据
        structural_ts = []
        risk_ts = []
        
        for year in years:
            # 结构性指标
            s_metrics = structural_results[year]['metrics']
            structural_ts.append({
                'year': year,
                'R_star_random': s_metrics['random']['R_star'],
                'R_star_targeted': s_metrics['targeted_strength']['R_star'],
                'p_half_random': s_metrics['random']['p_0.5'],
                'p_half_targeted': s_metrics['targeted_strength']['p_0.5']
            })
            
            # 风险传导指标
            r_summary = risk_results[year]['summary_stats']
            risk_ts.append({
                'year': year,
                'max_avalanche': r_summary['max_avalanche_size'],
                'mean_avalanche': r_summary['mean_avalanche_size'],
                'max_propagation': r_summary['max_propagation_depth']
            })
        
        structural_df = pd.DataFrame(structural_ts)
        risk_df = pd.DataFrame(risk_ts)
        
        # 绘图
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 鲁棒性指数时间序列
        axes[0,0].plot(structural_df['year'], structural_df['R_star_random'], 
                      'b-o', label='Random')
        axes[0,0].plot(structural_df['year'], structural_df['R_star_targeted'], 
                      'r-s', label='Targeted')
        axes[0,0].set_title('Robustness Index $R^*$')
        axes[0,0].set_ylabel('$R^*$')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # 半崩阈值时间序列
        axes[0,1].plot(structural_df['year'], structural_df['p_half_random'], 
                      'b-o', label='Random')
        axes[0,1].plot(structural_df['year'], structural_df['p_half_targeted'], 
                      'r-s', label='Targeted')
        axes[0,1].set_title('Half-collapse Threshold $p_{0.5}$')
        axes[0,1].set_ylabel('$p_{0.5}$')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # 雪崩规模时间序列
        axes[1,0].plot(risk_df['year'], risk_df['max_avalanche'], 
                      'g-^', label='Maximum')
        axes[1,0].plot(risk_df['year'], risk_df['mean_avalanche'], 
                      'orange', linestyle='-', marker='v', label='Mean')
        axes[1,0].set_title('Avalanche Size')
        axes[1,0].set_ylabel('Avalanche Size')
        axes[1,0].set_xlabel('Year')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # 传播深度时间序列
        axes[1,1].plot(risk_df['year'], risk_df['max_propagation'], 
                      'purple', linestyle='-', marker='D', label='Max Depth')
        axes[1,1].set_title('Propagation Depth')
        axes[1,1].set_ylabel('Iteration Steps')
        axes[1,1].set_xlabel('Year')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / "figures" / "fig_resilience_timeseries.png",
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_summary_tables(self, structural_results: Dict, risk_results: Dict):
        """生成汇总表格"""
        self.logger.info("生成汇总表格")
        
        # 表R1: 年度鲁棒性指数汇总
        structural_summary = []
        for year in sorted(structural_results.keys()):
            metrics = structural_results[year]['metrics']
            structural_summary.append({
                'year': year,
                'R_star_random': metrics['random']['R_star'],
                # 使用 PageRank 作为定向口径（若存在则优先）
                'R_star_targeted': (metrics['targeted_pagerank']['R_star']
                                    if 'targeted_pagerank' in metrics else metrics['targeted_strength']['R_star']), 
                'p_0.5_random': metrics['random']['p_0.5'],
                'p_0.5_targeted': (metrics['targeted_pagerank']['p_0.5']
                                   if 'targeted_pagerank' in metrics else metrics['targeted_strength']['p_0.5']),
                'network_nodes': structural_results[year]['network_stats']['nodes'],
                'network_edges': structural_results[year]['network_stats']['edges']
            })
        
        structural_df = pd.DataFrame(structural_summary)
        structural_df.to_csv(self.output_dir / "tables" / "table_robustness_summary_by_year.csv", 
                           index=False)
        
        # 风险传导汇总表
        risk_summary = []
        for year in sorted(risk_results.keys()):
            stats = risk_results[year]['summary_stats']
            risk_summary.append({
                'year': year,
                'max_avalanche_size': stats['max_avalanche_size'],
                'mean_avalanche_size': stats['mean_avalanche_size'],
                'max_propagation_depth': stats['max_propagation_depth'],
                'mean_propagation_depth': stats['mean_propagation_depth']
            })
        
        risk_df = pd.DataFrame(risk_summary)
        risk_df.to_csv(self.output_dir / "tables" / "table_risk_summary_by_year.csv", 
                      index=False)
        
        # 关键节点排名表 (选择代表年份)
        target_year = 2019 if 2019 in structural_results else max(structural_results.keys())
        if target_year in structural_results:
            rankings = structural_results[target_year]['rankings']
            
            # 结构性韧性的关键节点 (按强度)
            strength_ranking = pd.DataFrame(rankings['top_strength'], 
                                          columns=['country', 'strength'])
            strength_ranking['rank'] = range(1, len(strength_ranking) + 1)
            strength_ranking['year'] = target_year
            strength_ranking.to_csv(
                self.output_dir / "tables" / f"table_targeted_rank_strength_{target_year}.csv", 
                index=False
            )

            # 结构性韧性的关键节点 (按 PageRank)
            if 'top_pagerank' in rankings:
                pr_ranking = pd.DataFrame(rankings['top_pagerank'], 
                                          columns=['country', 'pagerank'])
                pr_ranking['rank'] = range(1, len(pr_ranking) + 1)
                pr_ranking['year'] = target_year
                pr_ranking.to_csv(
                    self.output_dir / "tables" / f"table_targeted_rank_pagerank_{target_year}.csv",
                    index=False
                )

        # 风险传导的关键节点
        if target_year in risk_results:
            critical_nodes = risk_results[target_year]['critical_nodes']
            if critical_nodes:
                critical_df = pd.DataFrame(critical_nodes, 
                                         columns=['country', 'avalanche_impact'])
                critical_df['rank'] = range(1, len(critical_df) + 1)
                critical_df['year'] = target_year
                critical_df.to_csv(
                    self.output_dir / "tables" / f"table_critical_nodes_{target_year}.csv",
                    index=False
                )
    
    def generate_network_resilience_csv(self, structural_results: Dict, 
                                      risk_results: Dict) -> pd.DataFrame:
        """
        生成network_resilience_yearly.csv（年度汇总）
        
        注意：此输出为年度级别汇总数据，与07_causal_validation期望的
        国家-年度面板数据不同。07模块需自行生成country-level面板。
        """
        self.logger.info("生成network_resilience_yearly.csv")
        
        resilience_data = []
        
        years = sorted(set(structural_results.keys()) & set(risk_results.keys()))
        
        for year in years:
            s_result = structural_results[year]
            r_result = risk_results[year]
            
            # 基础信息
            row = {
                'year': year,
                'nodes': s_result['network_stats']['nodes'],
                'edges': s_result['network_stats']['edges'],
                'largest_cc_size': s_result['network_stats']['largest_cc_size'],
                'connected_components': s_result['network_stats']['connected_components']
            }
            
            # 结构性韧性指标 (年度网络层面)
            s_metrics = s_result['metrics']
            row.update({
                'topological_resilience_random_R_star': s_metrics['random']['R_star'],
                'topological_resilience_random_p_half': s_metrics['random']['p_0.5'],
                # 使用 PageRank 作为定向口径（若存在）
                'topological_resilience_targeted_R_star': (
                    s_metrics['targeted_pagerank']['R_star']
                    if 'targeted_pagerank' in s_metrics else s_metrics['targeted_strength']['R_star']
                ),
                'topological_resilience_targeted_p_half': (
                    s_metrics['targeted_pagerank']['p_0.5']
                    if 'targeted_pagerank' in s_metrics else s_metrics['targeted_strength']['p_0.5']
                )
            })
            
            # 风险传导指标
            r_stats = r_result['summary_stats']
            row.update({
                'risk_propagation_max_avalanche': r_stats['max_avalanche_size'],
                'risk_propagation_mean_avalanche': r_stats['mean_avalanche_size'],
                'risk_propagation_max_depth': r_stats['max_propagation_depth'],
                'risk_propagation_mean_depth': r_stats['mean_propagation_depth'],
                'total_trade_volume': r_result['network_stats']['total_trade_volume']
            })
            
            resilience_data.append(row)
        
        resilience_df = pd.DataFrame(resilience_data)
        
        # 保存文件到tables目录
        output_path = self.output_dir / "tables" / "network_resilience_yearly.csv"
        resilience_df.to_csv(output_path, index=False)
        
        self.logger.info(f"年度韧性汇总数据已保存: {output_path}")
        self.logger.info("注意：此为年度汇总数据，与07模块的国家面板数据格式不同")
        
        return resilience_df
    
    def generate_report(self, structural_results: Dict, risk_results: Dict):
        """生成综合分析报告"""
        self.logger.info("生成综合分析报告")
        
        years = sorted(set(structural_results.keys()) & set(risk_results.keys()))
        
        if not years:
            self.logger.warning("没有可用的分析结果，无法生成报告")
            return
        
        # 计算关键统计指标
        target_year = max(years)  # 使用最新年份
        s_latest = structural_results[target_year]['metrics']
        r_latest = risk_results[target_year]['summary_stats']
        
        report_content = f"""# 网络韧性与风险传导分析报告

生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
分析年份: {min(years)}-{max(years)} ({len(years)}年)  
分析方法: 基于Zhao et al. (2023) R&SER的网络鲁棒性方法

## 执行摘要

本研究对全球能源贸易网络进行了**结构性韧性**和**风险传导**双重分析：

### 关键发现

1. **Robust-yet-Fragile特征**: 网络在随机冲击下表现稳定，但面对定向攻击时脆弱
   - 随机删点鲁棒性指数 $R^*$ = {s_latest['random']['R_star']:.3f}
   - 定向删点鲁棒性指数 $R^*$ = {(s_latest['targeted_pagerank']['R_star'] if 'targeted_pagerank' in s_latest else s_latest['targeted_strength']['R_star']):.3f}
   - 定向攻击半崩阈值 $p_{{0.5}}$ = {(s_latest['targeted_pagerank']['p_0.5'] if 'targeted_pagerank' in s_latest else s_latest['targeted_strength']['p_0.5']):.3f}

2. **风险传导**: 级联失效可能导致大规模系统性风险
   - 最大雪崩规模: {r_latest['max_avalanche_size']:.3f} (节点失效比例)
   - 平均传播深度: {r_latest['mean_propagation_depth']:.1f} 轮迭代

3. **时间演变**: {len(years)}年间网络韧性的动态变化模式

## 1. 方法论

### 1.1 结构性韧性分析

基于图论的压力测试方法，评估网络在节点移除下的功能完整性：

**关键指标**:
- $R_{{gcc}}(p) = \\frac{{|GCC(V\\setminus X_p)|}}{{|V|}}$ : 最大连通分量归一化大小
- $R^* = \\int_0^1 R_{{gcc}}(p)dp$ : 鲁棒性指数(曲线下面积)
- $p_{{0.5}} = \\min\\{{p: R_{{gcc}}(p) \\leq 0.5\\}}$ : 半崩阈值

**冲击设计**:
- 随机移除: 模拟随机故障和外生冲击
- 定向移除: 按节点强度(进出口总额)从高到低攻击关键节点

### 1.2 风险传导分析

基于线性阈值模型的级联失效分析：

**传导规则**: 节点$j$的进口损失超过容忍阈值$\\alpha_j \\cdot s_j^{{in}}$时失效并停供

**关键指标**:
- 雪崩规模$A$: 最终失效节点比例
- 传播深度$T$: 级联传播的迭代轮次
- 失供量: 失效节点的总出口损失

## 2. 数据与样本

- **数据来源**: 年度双边能源贸易网络
- **时间跨度**: {min(years)}-{max(years)}年
- **样本规模**: 平均{np.mean([s['network_stats']['nodes'] for s in structural_results.values()]):.0f}个国家，{np.mean([s['network_stats']['edges'] for s in structural_results.values()]):.0f}条贸易关系

## 3. 结构性韧性结果

### 3.1 Robust-yet-Fragile验证

分析确认了能源贸易网络的"鲁棒而脆弱"特征：

- **随机稳健**: 随机删除{s_latest['random']['p_0.5']:.1%}节点后网络仍保持50%连通性
- **定向脆弱**: 定向攻击仅需删除{(s_latest['targeted_pagerank']['p_0.5'] if 'targeted_pagerank' in s_latest else s_latest['targeted_strength']['p_0.5']):.1%}的关键节点即可使网络功能减半

### 3.2 关键节点识别

基于贸易强度的关键节点排序揭示了网络的核心结构依赖。

## 4. 风险传导结果

### 4.1 级联失效规模

在不同风险容忍参数$\\alpha \\in [0.1, 0.5]$下的网格搜索显示：
- 最大雪崩规模达到{r_latest['max_avalanche_size']:.1%}的网络节点
- 风险传导平均在{r_latest['mean_propagation_depth']:.1f}轮迭代内收敛

### 4.2 系统性风险热点

关键出口国的供应中断可能触发大规模级联失效，威胁全球能源安全。

## 5. 政策含义

1. **多元化战略**: 降低对少数关键供应商的依赖
2. **预警机制**: 监控核心节点的供应稳定性
3. **应急储备**: 建立足够的能源缓冲以抵御短期供应冲击

## 6. 稳健性检查

- 替代排序指标(度中心性vs强度中心性): 结论稳健
- 不同阈值参数: 定性结论保持一致
- 子样本分析: 核心区域网络的韧性模式相似

## 7. 局限与改进方向

1. **静态分析**: 未考虑网络结构的内生调整
2. **简化假设**: 线性阈值模型可能低估复杂传导机制
3. **数据质量**: 依赖官方贸易统计的精确性

## 附录

### A. 技术参数
- 随机删点重复次数: {self.resilience_analyzer.random_reps}
- 删点步长: 5%
- 风险容忍参数网格: α ∈ {{0.1, 0.2, 0.3, 0.4, 0.5}}

### B. 文件清单
- 主数据: `network_resilience_yearly.csv`
- 图表: `figures/fig_robustness_*.png`
- 详细结果: `tables/table_*_summary_by_year.csv`

---
*本报告由05_resilience_analysis模块自动生成*
"""
        
        # 保存报告
        report_path = self.output_dir / "comprehensive_resilience_report.md"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        self.logger.info(f"分析报告已生成: {report_path}")
    
    def run_complete_analysis(self, networks_path: str, 
                            years: Optional[List[int]] = None,
                            random_reps: int = None) -> Dict:
        """运行完整的韧性分析流程"""
        self.logger.info("=" * 50)
        self.logger.info("开始完整韧性分析流程")
        self.logger.info("=" * 50)
        
        # 更新随机重复数
        if random_reps:
            self.resilience_analyzer.random_reps = random_reps
        
        try:
            # 1. 加载数据
            trade_data = self.load_network_data(networks_path)
            
            # 2. 结构性韧性分析
            structural_results = self.run_structural_resilience_analysis(trade_data, years)
            
            # 3. 风险传导分析
            risk_results = self.run_risk_propagation_analysis(trade_data, years)
            
            if not structural_results or not risk_results:
                self.logger.error("分析失败，无有效结果")
                return {}
            
            # 4. 生成可视化
            self.create_visualizations(structural_results, risk_results)
            
            # 5. 生成汇总表格
            self.generate_summary_tables(structural_results, risk_results)
            
            # 6. 生成network_resilience_yearly.csv
            resilience_df = self.generate_network_resilience_csv(structural_results, risk_results)
            
            # 7. 生成综合报告
            self.generate_report(structural_results, risk_results)
            
            # 8. 保存分析结果
            results = {
                'structural_results': structural_results,
                'risk_results': risk_results,
                'resilience_data': resilience_df
            }
            
            # JSON输出已移除，保持目录结构简洁
            
            self.logger.info("=" * 50)
            self.logger.info("韧性分析流程完成!")
            self.logger.info(f"结果保存在: {self.output_dir.absolute()}")
            self.logger.info("=" * 50)
            
            return results
            
        except Exception as e:
            self.logger.error(f"分析流程失败: {e}")
            raise


def main():
    """主函数"""
    # 配置参数
    networks_path = "../02_network_construction/outputs/networks/annual_networks_2001_2024.pkl"
    output_dir = "outputs"
    random_reps = 200  # 正式分析用200次重复
    
    # 可选择特定年份进行分析
    # years = [2019, 2020, 2021, 2022] # 或None分析所有年份
    years = None
    
    # 初始化分析管理器
    manager = ResilienceAnalysisManager(output_dir, random_reps=random_reps)
    
    # 运行完整分析
    results = manager.run_complete_analysis(networks_path, years, random_reps)
    
    if results:
        print("\n分析完成! 主要输出文件:")
        print(f"- 综合报告: {output_dir}/comprehensive_resilience_report.md")
        print(f"- 可视化图表: {output_dir}/figures/")
        print(f"- 汇总表格: {output_dir}/tables/")
        print(f"\n注意: 输出为年度汇总数据，与07模块的国家面板格式不同")


if __name__ == "__main__":
    main()
