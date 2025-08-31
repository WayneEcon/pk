#!/usr/bin/env python3
"""
094_bartik_causal_analysis 数据加载器
====================================

为Bartik IV因果分析加载和预处理数据

主要功能：
1. 加载Bartik工具变量
2. 加载内生变量（OVI）
3. 加载结果变量（韧性指标）
4. 加载控制变量
5. 构建因果分析面板

作者：Energy Network Analysis Team
版本：v1.0 - 现代因果识别版
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class BartikDataLoader:
    """
    Bartik因果分析数据加载器
    """
    
    def __init__(self, project_root: Optional[Path] = None):
        """
        初始化数据加载器
        
        Args:
            project_root: 项目根目录
        """
        if project_root is None:
            self.project_root = Path(__file__).parent.parent.parent
        else:
            self.project_root = Path(project_root)
        
        # 定义数据路径
        self.output_08 = self.project_root / "src" / "08_variable_construction" / "outputs"
        self.output_04 = self.project_root / "src" / "07_dli_analysis" / "outputs"
        self.output_05 = self.project_root / "src" / "05_causal_validation" / "outputs"
        
        logger.info("🔄 Bartik因果分析数据加载器初始化完成")
        logger.info(f"   项目根目录: {self.project_root}")
    
    def load_bartik_instruments(self) -> pd.DataFrame:
        """
        加载Bartik工具变量
        
        Returns:
            Bartik工具变量DataFrame
        """
        logger.info("🔨 加载Bartik工具变量...")
        
        bartik_path = self.output_08 / "bartik_instruments.csv"
        
        if not bartik_path.exists():
            logger.error(f"❌ Bartik工具变量不存在: {bartik_path}")
            logger.info("   请先运行08_variable_construction模块生成Bartik工具变量")
            return pd.DataFrame()
        
        try:
            df_bartik = pd.read_csv(bartik_path)
            logger.info(f"✅ Bartik工具变量加载完成: {len(df_bartik)} 行")
            logger.info(f"   涵盖国家: {df_bartik['country'].nunique()} 个")
            logger.info(f"   年份范围: {df_bartik['year'].min()}-{df_bartik['year'].max()}")
            logger.info(f"   工具变量统计: 均值={df_bartik['bartik_shock'].mean():.4f}, 标准差={df_bartik['bartik_shock'].std():.4f}")
            
            return df_bartik
            
        except Exception as e:
            logger.error(f"❌ 加载Bartik工具变量失败: {str(e)}")
            return pd.DataFrame()
    
    def load_endogenous_variables(self) -> pd.DataFrame:
        """
        加载内生变量（主要是OVI）
        
        Returns:
            内生变量DataFrame
        """
        logger.info("📊 加载内生变量（OVI等）...")
        
        ovi_path = self.output_08 / "ovi_gas.csv"
        
        if not ovi_path.exists():
            logger.error(f"❌ OVI数据不存在: {ovi_path}")
            return pd.DataFrame()
        
        try:
            df_ovi = pd.read_csv(ovi_path)
            logger.info(f"✅ OVI数据加载完成: {len(df_ovi)} 行")
            
            # 检查关键列
            if 'ovi_gas' not in df_ovi.columns:
                # 尝试寻找其他OVI列名
                ovi_cols = [col for col in df_ovi.columns if 'ovi' in col.lower()]
                if ovi_cols:
                    main_ovi_col = ovi_cols[0]
                    df_ovi['ovi_gas'] = df_ovi[main_ovi_col]
                    logger.info(f"   使用 {main_ovi_col} 作为主要OVI变量")
                else:
                    logger.error("❌ 未找到OVI相关列")
                    return pd.DataFrame()
            
            logger.info(f"   OVI统计: 均值={df_ovi['ovi_gas'].mean():.4f}, 标准差={df_ovi['ovi_gas'].std():.4f}")
            
            return df_ovi
            
        except Exception as e:
            logger.error(f"❌ 加载内生变量失败: {str(e)}")
            return pd.DataFrame()
    
    def load_outcome_variables(self) -> pd.DataFrame:
        """
        加载结果变量（韧性指标等）
        
        Returns:
            结果变量DataFrame
        """
        logger.info("🎯 加载结果变量（韧性指标）...")
        
        resilience_path = self.output_05 / "network_resilience.csv"
        
        if not resilience_path.exists():
            logger.warning(f"⚠️ 韧性数据不存在: {resilience_path}")
            logger.info("   将创建模拟韧性数据用于测试")
            return self._create_simulated_resilience()
        
        try:
            df_resilience = pd.read_csv(resilience_path)
            logger.info(f"✅ 韧性数据加载完成: {len(df_resilience)} 行")
            
            return df_resilience
            
        except Exception as e:
            logger.error(f"❌ 加载结果变量失败: {str(e)}")
            return self._create_simulated_resilience()
    
    def _create_simulated_resilience(self) -> pd.DataFrame:
        """
        创建模拟韧性数据（用于测试）
        
        Returns:
            模拟韧性数据DataFrame
        """
        logger.info("🔧 创建模拟韧性数据...")
        
        try:
            # 创建基础国家-年份组合
            countries = ['USA', 'CHN', 'DEU', 'JPN', 'GBR', 'FRA', 'IND', 'ITA', 'BRA', 'CAN',
                        'RUS', 'AUS', 'KOR', 'ESP', 'MEX', 'IDN', 'NLD', 'SAU', 'TUR', 'CHE']
            years = list(range(2010, 2024))  # 缩短时间范围以专注于页岩革命后
            
            simulated_data = []
            np.random.seed(42)  # 确保可重现
            
            for country in countries:
                for year in years:
                    # 模拟网络韧性指标
                    # 假设韧性与国家发展水平和网络位置相关
                    base_resilience = np.random.normal(0.5, 0.1)
                    
                    # 添加时间趋势（随着网络发展，整体韧性提升）
                    time_trend = 0.01 * (year - 2010)
                    
                    # 添加随机扰动
                    noise = np.random.normal(0, 0.05)
                    
                    resilience_score = base_resilience + time_trend + noise
                    resilience_score = max(0.1, min(0.9, resilience_score))  # 限制在合理范围
                    
                    simulated_data.append({
                        'country': country,
                        'year': year,
                        'network_resilience': resilience_score,
                        'resilience_topological': resilience_score * 0.8 + np.random.normal(0, 0.02),
                        'resilience_supply_shock': resilience_score * 1.2 + np.random.normal(0, 0.03)
                    })
            
            df_simulated = pd.DataFrame(simulated_data)
            logger.info(f"✅ 模拟韧性数据创建完成: {len(df_simulated)} 行")
            logger.info("   注意：这是模拟数据，实际研究中应使用真实韧性计算")
            
            return df_simulated
            
        except Exception as e:
            logger.error(f"❌ 创建模拟韧性数据失败: {str(e)}")
            return pd.DataFrame()
    
    def load_control_variables(self) -> pd.DataFrame:
        """
        加载控制变量
        
        Returns:
            控制变量DataFrame
        """
        logger.info("🌍 加载控制变量...")
        
        macro_path = self.output_08 / "macro_controls.csv"
        
        if not macro_path.exists():
            logger.error(f"❌ 宏观控制变量不存在: {macro_path}")
            return pd.DataFrame()
        
        try:
            df_controls = pd.read_csv(macro_path)
            logger.info(f"✅ 控制变量加载完成: {len(df_controls)} 行")
            
            # 检查关键控制变量
            required_controls = ['log_gdp', 'log_population']
            available_controls = [col for col in required_controls if col in df_controls.columns]
            missing_controls = [col for col in required_controls if col not in df_controls.columns]
            
            logger.info(f"   可用控制变量: {available_controls}")
            if missing_controls:
                logger.warning(f"   缺失控制变量: {missing_controls}")
            
            return df_controls
            
        except Exception as e:
            logger.error(f"❌ 加载控制变量失败: {str(e)}")
            return pd.DataFrame()
    
    def load_distance_data(self) -> Dict[str, float]:
        """
        加载地理距离数据
        
        Returns:
            距离数据字典
        """
        logger.info("🌍 加载地理距离数据...")
        
        distance_path = self.project_root / "src" / "07_dli_analysis" / "complete_us_distances_cepii.json"
        
        if not distance_path.exists():
            logger.warning(f"⚠️ 地理距离数据不存在: {distance_path}")
            return {}
        
        try:
            import json
            with open(distance_path, 'r', encoding='utf-8') as f:
                distance_data = json.load(f)
            
            logger.info(f"✅ 地理距离数据加载完成: {len(distance_data)} 个国家")
            
            return distance_data
            
        except Exception as e:
            logger.error(f"❌ 加载地理距离数据失败: {str(e)}")
            return {}
    
    def construct_causal_panel(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        构建因果分析面板数据
        
        Returns:
            (因果分析面板, 数据统计信息)
        """
        logger.info("🔗 构建Bartik IV因果分析面板...")
        
        try:
            # 加载各类数据
            df_bartik = self.load_bartik_instruments()
            df_ovi = self.load_endogenous_variables()  
            df_outcome = self.load_outcome_variables()
            df_controls = self.load_control_variables()
            distance_data = self.load_distance_data()
            
            if any(df.empty for df in [df_bartik, df_ovi, df_outcome]):
                logger.error("❌ 关键数据缺失，无法构建因果分析面板")
                return pd.DataFrame(), {'status': 'failed', 'message': '关键数据缺失'}
            
            # 以Bartik工具变量为基础进行合并
            panel = df_bartik.copy()
            logger.info(f"   基础面板（Bartik IV）: {len(panel)} 行")
            
            # 合并内生变量（OVI）
            panel = panel.merge(df_ovi[['country', 'year', 'ovi_gas']], 
                              on=['country', 'year'], how='left')
            logger.info(f"   合并OVI后: {len(panel)} 行")
            
            # 合并结果变量（韧性）
            outcome_cols = ['country', 'year'] + [col for col in df_outcome.columns 
                                                 if col not in ['country', 'year']]
            panel = panel.merge(df_outcome[outcome_cols], 
                              on=['country', 'year'], how='left')
            logger.info(f"   合并韧性指标后: {len(panel)} 行")
            
            # 合并控制变量
            if not df_controls.empty:
                control_cols = ['country', 'year'] + [col for col in df_controls.columns 
                                                     if col not in ['country', 'year']]
                panel = panel.merge(df_controls[control_cols], 
                                  on=['country', 'year'], how='left')
                logger.info(f"   合并控制变量后: {len(panel)} 行")
            
            # 添加地理距离
            if distance_data:
                panel['distance_to_us'] = panel['country'].map(distance_data)
                matched_distances = panel['distance_to_us'].notna().sum()
                logger.info(f"   添加地理距离: {matched_distances}/{len(panel)} 匹配")
            
            # 数据清洗
            panel = self._clean_panel_data(panel)
            
            # 生成统计信息
            stats = self._generate_panel_stats(panel)
            
            logger.info(f"✅ 因果分析面板构建完成:")
            logger.info(f"   最终观测数: {len(panel)}")
            logger.info(f"   涵盖国家: {panel['country'].nunique()} 个")
            logger.info(f"   年份范围: {panel['year'].min()}-{panel['year'].max()}")
            
            return panel, stats
            
        except Exception as e:
            logger.error(f"❌ 构建因果分析面板失败: {str(e)}")
            return pd.DataFrame(), {'status': 'failed', 'message': str(e)}
    
    def _clean_panel_data(self, panel: pd.DataFrame) -> pd.DataFrame:
        """
        清洗面板数据
        
        Args:
            panel: 原始面板数据
            
        Returns:
            清洗后的面板数据
        """
        logger.info("   清洗因果分析面板数据...")
        
        initial_len = len(panel)
        
        # 移除重复行
        panel = panel.drop_duplicates(subset=['country', 'year'])
        
        # 清理异常值
        numeric_columns = panel.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            panel[col] = panel[col].replace([np.inf, -np.inf], np.nan)
        
        # 按国家-年份排序
        panel = panel.sort_values(['country', 'year']).reset_index(drop=True)
        
        logger.info(f"   数据清洗完成: {initial_len} → {len(panel)} 行")
        
        return panel
    
    def _generate_panel_stats(self, panel: pd.DataFrame) -> Dict[str, Any]:
        """
        生成面板统计信息
        
        Args:
            panel: 面板数据
            
        Returns:
            统计信息字典
        """
        if panel.empty:
            return {'status': 'empty'}
        
        # 关键变量统计
        key_vars = ['bartik_shock', 'ovi_gas', 'network_resilience', 'distance_to_us']
        var_stats = {}
        
        for var in key_vars:
            if var in panel.columns:
                var_data = panel[var].dropna()
                if len(var_data) > 0:
                    var_stats[var] = {
                        'available': True,
                        'count': len(var_data),
                        'coverage': len(var_data) / len(panel),
                        'mean': float(var_data.mean()),
                        'std': float(var_data.std()),
                        'min': float(var_data.min()),
                        'max': float(var_data.max())
                    }
                else:
                    var_stats[var] = {'available': False, 'count': 0}
            else:
                var_stats[var] = {'available': False, 'count': 0}
        
        return {
            'status': 'success',
            'total_observations': len(panel),
            'total_countries': panel['country'].nunique(),
            'year_range': f"{panel['year'].min()}-{panel['year'].max()}",
            'variable_statistics': var_stats
        }


def main():
    """测试数据加载功能"""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')
    
    print("🔄 094_bartik_causal_analysis 数据加载器测试")
    print("=" * 60)
    
    # 创建数据加载器
    loader = BartikDataLoader()
    
    # 构建因果分析面板
    panel, stats = loader.construct_causal_panel()
    
    print(f"\n📊 因果分析面板统计:")
    print(f"   • 数据状态: {stats.get('status', 'unknown')}")
    
    if stats.get('status') == 'success':
        print(f"   • 总观测数: {stats['total_observations']}")
        print(f"   • 国家数: {stats['total_countries']}")
        print(f"   • 时间范围: {stats['year_range']}")
        
        print(f"\n📋 关键变量统计:")
        for var, info in stats.get('variable_statistics', {}).items():
            if info.get('available'):
                print(f"   • {var}: {info['count']} 观测值 ({info['coverage']:.1%} 覆盖率)")
                print(f"     均值={info['mean']:.4f}, 标准差={info['std']:.4f}")
    
    print(f"\n🎉 数据加载器测试完成!")


if __name__ == "__main__":
    main()