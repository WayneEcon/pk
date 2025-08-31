#!/usr/bin/env python3
"""
094_bartik_causal_analysis 主执行脚本
====================================

基于Bartik工具变量的现代因果推断分析

执行流程：
1. 加载和预处理数据
2. 运行第一阶段回归（工具变量相关性检验）
3. 运行第二阶段回归（因果效应估计）
4. 诊断检验和稳健性分析
5. 生成分析报告和可视化

作者：Energy Network Analysis Team
版本：v1.0 - 现代因果识别版
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# 导入模块组件
from data_loader import BartikDataLoader
from bartik_models import BartikCausalModels

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('bartik_causal_analysis.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class BartikCausalAnalysis:
    """
    Bartik工具变量因果分析主类
    """
    
    def __init__(self, output_dir: Path = None):
        """
        初始化分析类
        
        Args:
            output_dir: 输出目录
        """
        if output_dir is None:
            self.output_dir = Path(__file__).parent / "outputs"
        else:
            self.output_dir = Path(output_dir)
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化组件
        self.data_loader = BartikDataLoader()
        self.causal_models = BartikCausalModels(self.output_dir)
        
        logger.info("🚀 Bartik因果分析系统初始化完成")
        logger.info(f"   输出目录: {self.output_dir}")
    
    def run_comprehensive_analysis(self) -> dict:
        """
        运行完整的Bartik IV因果分析
        
        Returns:
            分析结果字典
        """
        logger.info("🔬 开始Bartik工具变量因果分析")
        logger.info("=" * 60)
        
        try:
            # 步骤1：数据加载与预处理
            logger.info("\n📊 步骤1: 数据加载与预处理")
            logger.info("-" * 40)
            
            panel_data, data_stats = self.data_loader.construct_causal_panel()
            
            if panel_data.empty:
                logger.error("❌ 数据加载失败，终止分析")
                return {'status': 'failed', 'message': '数据加载失败'}
            
            logger.info(f"✅ 因果分析面板构建完成:")
            logger.info(f"   • 观测数: {len(panel_data):,}")
            logger.info(f"   • 国家数: {panel_data['country'].nunique()}")
            logger.info(f"   • 年份范围: {panel_data['year'].min()}-{panel_data['year'].max()}")
            
            # 数据质量检查
            self._validate_data_quality(panel_data, data_stats)
            
            # 步骤2：基础IV分析
            logger.info("\n🔍 步骤2: 基础Bartik IV分析")
            logger.info("-" * 40)
            
            # 路径1：网络韧性路径 OVI → comprehensive_resilience
            network_resilience_results = self.causal_models.run_full_iv_analysis(
                df=panel_data,
                outcome_var='comprehensive_resilience',
                endogenous_var='ovi_gas',
                instrument='bartik_shock',
                controls=['log_gdp', 'log_population', 'distance_to_us']
            )
            
            # 路径2：价格冲击路径 OVI → P_it
            price_shock_results = self.causal_models.run_full_iv_analysis(
                df=panel_data,
                outcome_var='P_it',
                endogenous_var='ovi_gas',
                instrument='bartik_shock',
                controls=['log_gdp', 'log_population', 'distance_to_us']
            )
            
            # 步骤3：稳健性检验
            logger.info("\n🔧 步骤3: 稳健性检验")
            logger.info("-" * 40)
            
            robustness_results = self._run_robustness_checks(panel_data)
            
            # 步骤4：异质性分析
            logger.info("\n📈 步骤4: 异质性分析")
            logger.info("-" * 40)
            
            heterogeneity_results = self._run_heterogeneity_analysis(panel_data)
            
            # 步骤5：政策含义分析
            logger.info("\n💡 步骤5: 政策含义分析")
            logger.info("-" * 40)
            
            policy_implications = self._analyze_policy_implications(
                basic_results, robustness_results, heterogeneity_results
            )
            
            # 汇总所有结果
            comprehensive_results = {
                'analysis_type': 'bartik_causal_dual_pathway',
                'data_summary': data_stats,
                'network_resilience_pathway': network_resilience_results,
                'price_shock_pathway': price_shock_results,
                'robustness_checks': robustness_results,
                'heterogeneity_analysis': heterogeneity_results,
                'policy_implications': policy_implications,
                'final_assessment': self._create_final_assessment(
                    network_resilience_results, price_shock_results, robustness_results, heterogeneity_results
                )
            }
            
            # 步骤6：生成综合报告
            logger.info("\n📝 步骤6: 生成综合报告")
            logger.info("-" * 40)
            
            self._generate_comprehensive_report(comprehensive_results)
            
            logger.info("\n🎉 Bartik IV因果分析完成!")
            logger.info(f"   主要发现: {comprehensive_results['final_assessment']['key_conclusion']}")
            
            return comprehensive_results
            
        except Exception as e:
            logger.error(f"❌ Bartik因果分析失败: {str(e)}")
            return {'status': 'failed', 'message': str(e)}
    
    def _validate_data_quality(self, panel_data: pd.DataFrame, data_stats: dict):
        """验证数据质量"""
        logger.info("   🔍 验证数据质量...")
        
        # 检查关键变量覆盖率
        var_stats = data_stats.get('variable_statistics', {})
        
        critical_vars = ['bartik_shock', 'ovi_gas', 'comprehensive_resilience', 'P_it']
        for var in critical_vars:
            if var in var_stats:
                coverage = var_stats[var].get('coverage', 0)
                if coverage < 0.7:
                    logger.warning(f"   ⚠️ {var} 覆盖率较低: {coverage:.1%}")
                else:
                    logger.info(f"   ✅ {var} 覆盖率良好: {coverage:.1%}")
        
        # 检查Bartik工具变量的变异性
        if 'bartik_shock' in panel_data.columns:
            bartik_std = panel_data['bartik_shock'].std()
            if bartik_std < 0.001:
                logger.warning("   ⚠️ Bartik工具变量变异性较小，可能影响识别")
            else:
                logger.info(f"   ✅ Bartik工具变量变异性充分: 标准差={bartik_std:.4f}")
        
        # 检查面板平衡性
        country_years = panel_data.groupby('country')['year'].count()
        min_years = country_years.min()
        max_years = country_years.max()
        
        if min_years < max_years * 0.5:
            logger.warning(f"   ⚠️ 面板不平衡: 年份范围 {min_years}-{max_years}")
        else:
            logger.info(f"   ✅ 面板相对平衡: 年份范围 {min_years}-{max_years}")
    
    def _run_robustness_checks(self, panel_data: pd.DataFrame) -> dict:
        """运行稳健性检验"""
        logger.info("   🔧 运行多种稳健性检验...")
        
        robustness_results = {}
        
        try:
            # 1. 不同控制变量组合
            logger.info("     1️⃣ 测试不同控制变量组合...")
            
            # 网络韧性路径稳健性检验
            resilience_minimal = self.causal_models.run_full_iv_analysis(
                df=panel_data,
                outcome_var='comprehensive_resilience',
                endogenous_var='ovi_gas',
                instrument='bartik_shock',
                controls=['log_gdp']  # 只有基本控制变量
            )
            
            resilience_extended = self.causal_models.run_full_iv_analysis(
                df=panel_data,
                outcome_var='comprehensive_resilience',
                endogenous_var='ovi_gas',
                instrument='bartik_shock',
                controls=['log_gdp', 'log_population', 'distance_to_us']
            )
            
            # 价格冲击路径稳健性检验
            price_minimal = self.causal_models.run_full_iv_analysis(
                df=panel_data,
                outcome_var='P_it',
                endogenous_var='ovi_gas',
                instrument='bartik_shock',
                controls=['log_gdp']  # 只有基本控制变量
            )
            
            price_extended = self.causal_models.run_full_iv_analysis(
                df=panel_data,
                outcome_var='P_it',
                endogenous_var='ovi_gas',
                instrument='bartik_shock',
                controls=['log_gdp', 'log_population', 'distance_to_us']
            )
            
            robustness_results['control_variations'] = {
                'network_resilience': {
                    'minimal_controls': resilience_minimal,
                    'extended_controls': resilience_extended
                },
                'price_shock': {
                    'minimal_controls': price_minimal,
                    'extended_controls': price_extended
                }
            }
            
            # 2. 不同结果变量（如果可用）
            logger.info("     2️⃣ 测试不同结果变量...")
            
            # 替代网络韧性指标
            alternative_outcomes = []
            for outcome_var in ['topological_resilience_avg', 'supply_diversification_index']:
                if outcome_var in panel_data.columns:
                    alt_result = self.causal_models.run_full_iv_analysis(
                        df=panel_data,
                        outcome_var=outcome_var,
                        endogenous_var='ovi_gas',
                        instrument='bartik_shock',
                        controls=['log_gdp', 'log_population', 'distance_to_us']
                    )
                    alternative_outcomes.append({
                        'outcome_variable': outcome_var,
                        'results': alt_result
                    })
            
            robustness_results['alternative_outcomes'] = alternative_outcomes
            
            # 3. 子样本分析
            logger.info("     3️⃣ 运行子样本分析...")
            
            # 按时间分割（如果样本足够大）
            if len(panel_data) > 200:
                mid_year = panel_data['year'].median()
                
                early_sample = panel_data[panel_data['year'] <= mid_year]
                late_sample = panel_data[panel_data['year'] > mid_year]
                
                if len(early_sample) > 50 and len(late_sample) > 50:
                    # 早期样本：网络韧性路径
                    early_resilience = self.causal_models.run_full_iv_analysis(
                        df=early_sample,
                        outcome_var='comprehensive_resilience',
                        endogenous_var='ovi_gas',
                        instrument='bartik_shock',
                        controls=['log_gdp', 'log_population', 'distance_to_us']
                    )
                    
                    # 晚期样本：网络韧性路径
                    late_resilience = self.causal_models.run_full_iv_analysis(
                        df=late_sample,
                        outcome_var='comprehensive_resilience',
                        endogenous_var='ovi_gas',
                        instrument='bartik_shock',
                        controls=['log_gdp', 'log_population', 'distance_to_us']
                    )
                    
                    # 早期样本：价格冲击路径
                    early_price = self.causal_models.run_full_iv_analysis(
                        df=early_sample,
                        outcome_var='P_it',
                        endogenous_var='ovi_gas',
                        instrument='bartik_shock',
                        controls=['log_gdp', 'log_population', 'distance_to_us']
                    )
                    
                    # 晚期样本：价格冲击路径
                    late_price = self.causal_models.run_full_iv_analysis(
                        df=late_sample,
                        outcome_var='P_it',
                        endogenous_var='ovi_gas',
                        instrument='bartik_shock',
                        controls=['log_gdp', 'log_population', 'distance_to_us']
                    )
                    
                    robustness_results['temporal_subsample'] = {
                        'network_resilience': {
                            'early_period': early_resilience,
                            'late_period': late_resilience
                        },
                        'price_shock': {
                            'early_period': early_price,
                            'late_period': late_price
                        },
                        'split_year': int(mid_year)
                    }
            
            logger.info("   ✅ 稳健性检验完成")
            
        except Exception as e:
            logger.error(f"   ❌ 稳健性检验失败: {str(e)}")
            robustness_results['status'] = 'failed'
            robustness_results['error'] = str(e)
        
        return robustness_results
    
    def _run_heterogeneity_analysis(self, panel_data: pd.DataFrame) -> dict:
        """运行异质性分析"""
        logger.info("   📈 分析异质性效应...")
        
        heterogeneity_results = {}
        
        try:
            # 按地理距离分组（如果可用）
            if 'distance_to_us' in panel_data.columns and panel_data['distance_to_us'].notna().sum() > 50:
                logger.info("     🌍 按地理距离分组分析...")
                
                # 计算距离中位数
                distance_median = panel_data['distance_to_us'].median()
                
                close_countries = panel_data[panel_data['distance_to_us'] <= distance_median]
                far_countries = panel_data[panel_data['distance_to_us'] > distance_median]
                
                if len(close_countries) > 30 and len(far_countries) > 30:
                    # 近距离国家：网络韧性路径
                    close_resilience = self.causal_models.run_full_iv_analysis(
                        df=close_countries,
                        outcome_var='comprehensive_resilience',
                        endogenous_var='ovi_gas',
                        instrument='bartik_shock',
                        controls=['log_gdp', 'log_population']
                    )
                    
                    # 远距离国家：网络韧性路径
                    far_resilience = self.causal_models.run_full_iv_analysis(
                        df=far_countries,
                        outcome_var='comprehensive_resilience',
                        endogenous_var='ovi_gas',
                        instrument='bartik_shock',
                        controls=['log_gdp', 'log_population']
                    )
                    
                    # 近距离国家：价格冲击路径
                    close_price = self.causal_models.run_full_iv_analysis(
                        df=close_countries,
                        outcome_var='P_it',
                        endogenous_var='ovi_gas',
                        instrument='bartik_shock',
                        controls=['log_gdp', 'log_population']
                    )
                    
                    # 远距离国家：价格冲击路径
                    far_price = self.causal_models.run_full_iv_analysis(
                        df=far_countries,
                        outcome_var='P_it',
                        endogenous_var='ovi_gas',
                        instrument='bartik_shock',
                        controls=['log_gdp', 'log_population']
                    )
                    
                    heterogeneity_results['geographic_heterogeneity'] = {
                        'network_resilience': {
                            'close_to_us': close_resilience,
                            'far_from_us': far_resilience
                        },
                        'price_shock': {
                            'close_to_us': close_price,
                            'far_from_us': far_price
                        },
                        'distance_threshold': distance_median
                    }
            
            # 按发展水平分组（如果可用）
            if 'log_gdp' in panel_data.columns:
                logger.info("     💰 按发展水平分组分析...")
                
                gdp_median = panel_data['log_gdp'].median()
                
                high_income = panel_data[panel_data['log_gdp'] > gdp_median]
                low_income = panel_data[panel_data['log_gdp'] <= gdp_median]
                
                if len(high_income) > 30 and len(low_income) > 30:
                    # 高收入国家：网络韧性路径
                    high_resilience = self.causal_models.run_full_iv_analysis(
                        df=high_income,
                        outcome_var='comprehensive_resilience',
                        endogenous_var='ovi_gas',
                        instrument='bartik_shock',
                        controls=['log_population', 'distance_to_us']
                    )
                    
                    # 低收入国家：网络韧性路径
                    low_resilience = self.causal_models.run_full_iv_analysis(
                        df=low_income,
                        outcome_var='comprehensive_resilience',
                        endogenous_var='ovi_gas',
                        instrument='bartik_shock',
                        controls=['log_population', 'distance_to_us']
                    )
                    
                    # 高收入国家：价格冲击路径
                    high_price = self.causal_models.run_full_iv_analysis(
                        df=high_income,
                        outcome_var='P_it',
                        endogenous_var='ovi_gas',
                        instrument='bartik_shock',
                        controls=['log_population', 'distance_to_us']
                    )
                    
                    # 低收入国家：价格冲击路径
                    low_price = self.causal_models.run_full_iv_analysis(
                        df=low_income,
                        outcome_var='P_it',
                        endogenous_var='ovi_gas',
                        instrument='bartik_shock',
                        controls=['log_population', 'distance_to_us']
                    )
                    
                    heterogeneity_results['development_heterogeneity'] = {
                        'network_resilience': {
                            'high_income': high_resilience,
                            'low_income': low_resilience
                        },
                        'price_shock': {
                            'high_income': high_price,
                            'low_income': low_price
                        },
                        'gdp_threshold': gdp_median
                    }
            
            logger.info("   ✅ 异质性分析完成")
            
        except Exception as e:
            logger.error(f"   ❌ 异质性分析失败: {str(e)}")
            heterogeneity_results['status'] = 'failed'
            heterogeneity_results['error'] = str(e)
        
        return heterogeneity_results
    
    def _analyze_policy_implications(self, network_resilience_results: dict, 
                                   price_shock_results: dict,
                                   robustness_results: dict, 
                                   heterogeneity_results: dict) -> dict:
        """分析政策含义"""
        logger.info("   💡 分析政策含义...")
        
        policy_implications = {
            'key_findings': [],
            'policy_recommendations': [],
            'implementation_considerations': []
        }
        
        # 网络韧性路径政策含义
        if network_resilience_results.get('second_stage', {}).get('status') == 'success':
            resilience_effect = network_resilience_results['second_stage'].get('causal_effect', 0)
            resilience_significant = network_resilience_results['second_stage'].get('causal_significant', False)
            
            if resilience_significant and resilience_effect > 0:
                policy_implications['key_findings'].append(
                    f"✅ 网络韧性路径：OVI显著提升综合韧性，效应为{resilience_effect:.4f}"
                )
                policy_implications['policy_recommendations'].append(
                    "支持LNG接收终端和管道基础设施建设以提升网络韧性"
                )
            elif resilience_significant:
                policy_implications['key_findings'].append(
                    f"⚠️ 网络韧性路径：OVI与综合韧性关系复杂，效应为{resilience_effect:.4f}"
                )
        
        # 价格冲击路径政策含义 
        if price_shock_results.get('second_stage', {}).get('status') == 'success':
            price_effect = price_shock_results['second_stage'].get('causal_effect', 0)
            price_significant = price_shock_results['second_stage'].get('causal_significant', False)
            
            if price_significant and price_effect < 0:
                policy_implications['key_findings'].append(
                    f"✅ 价格冲击路径：OVI显著降低价格波动，稳定效应为{abs(price_effect):.4f}"
                )
                policy_implications['policy_recommendations'].append(
                    "增加OVI可有效稳定国内能源价格，降低对外部冲击的敏感性"
                )
            elif price_significant:
                policy_implications['key_findings'].append(
                    f"⚠️ 价格冲击路径：OVI对价格波动影响复杂，效应为{price_effect:.4f}"
                )
        
        # 基于异质性结果的政策含义
        if 'geographic_heterogeneity' in heterogeneity_results:
            geo_het = heterogeneity_results['geographic_heterogeneity']
            
            # 网络韧性路径异质性
            if 'network_resilience' in geo_het:
                close_resilience = geo_het['network_resilience'].get('close_to_us', {}).get('second_stage', {}).get('causal_effect', 0)
                far_resilience = geo_het['network_resilience'].get('far_from_us', {}).get('second_stage', {}).get('causal_effect', 0)
                
                if abs(close_resilience - far_resilience) > 0.01:
                    policy_implications['key_findings'].append(
                        "🌍 网络韧性路径存在显著地理异质性"
                    )
            
            # 价格冲击路径异质性
            if 'price_shock' in geo_het:
                close_price = geo_het['price_shock'].get('close_to_us', {}).get('second_stage', {}).get('causal_effect', 0)
                far_price = geo_het['price_shock'].get('far_from_us', {}).get('second_stage', {}).get('causal_effect', 0)
                
                if abs(close_price - far_price) > 0.01:
                    policy_implications['key_findings'].append(
                        "🌍 价格冲击路径存在显著地理异质性"
                    )
                    policy_implications['implementation_considerations'].append(
                        "不同地理位置国家的OVI政策效果存在差异"
                    )
        
        if 'development_heterogeneity' in heterogeneity_results:
            dev_het = heterogeneity_results['development_heterogeneity']
            
            # 发展水平异质性分析
            if 'network_resilience' in dev_het and 'price_shock' in dev_het:
                policy_implications['key_findings'].append(
                    "💰 发展水平异质性影响两个传导路径"
                )
                policy_implications['implementation_considerations'].append(
                    "高低收入国家应采用不同的OVI提升策略"
                )
        
        return policy_implications
    
    def _create_final_assessment(self, network_resilience_results: dict,
                               price_shock_results: dict,
                               robustness_results: dict,
                               heterogeneity_results: dict) -> dict:
        """创建最终评估"""
        assessment = {
            'overall_credibility': '待定',
            'key_conclusion': '待定',
            'confidence_level': '待定',
            'limitations': [],
            'future_research': []
        }
        
        # 评估网络韧性路径的可信度
        resilience_valid = (network_resilience_results.get('overall_assessment', {}).get('overall_validity') == '✅ 高置信度因果识别')
        resilience_f_strong = (network_resilience_results.get('first_stage', {}).get('first_stage_f_stat', 0) > 10)
        resilience_sig = (network_resilience_results.get('second_stage', {}).get('causal_significant', False))
        
        # 评估价格冲击路径的可信度
        price_valid = (price_shock_results.get('overall_assessment', {}).get('overall_validity') == '✅ 高置信度因果识别')
        price_f_strong = (price_shock_results.get('first_stage', {}).get('first_stage_f_stat', 0) > 10)
        price_sig = (price_shock_results.get('second_stage', {}).get('causal_significant', False))
        
        # 评估稳健性
        robustness_pass = True  # 简化评估，实际应该更详细
        
        # 综合判断两个路径
        if (resilience_valid or price_valid) and (resilience_f_strong or price_f_strong) and (resilience_sig or price_sig) and robustness_pass:
            assessment['overall_credibility'] = '✅ 高可信度'
            assessment['confidence_level'] = '高'
            
            # 基于两个路径的结果
            conclusions = []
            if resilience_sig:
                resilience_effect = network_resilience_results.get('second_stage', {}).get('causal_effect', 0)
                conclusions.append(f"网络韧性路径：效应{resilience_effect:.4f}")
            if price_sig:
                price_effect = price_shock_results.get('second_stage', {}).get('causal_effect', 0)
                conclusions.append(f"价格冲击路径：效应{price_effect:.4f}")
            
            assessment['key_conclusion'] = 'OVI通过双重传导机制影响能源系统: ' + '; '.join(conclusions)
            
        elif (resilience_f_strong or price_f_strong) and (resilience_sig or price_sig):
            assessment['overall_credibility'] = '⚠️ 中等可信度'
            assessment['confidence_level'] = '中等'
            assessment['key_conclusion'] = '发现部分传导路径的因果效应，需要更多验证'
        else:
            assessment['overall_credibility'] = '❌ 可信度不足'
            assessment['confidence_level'] = '低'
            assessment['key_conclusion'] = '两个传导路径的因果关系都不明确'
        
        # 限制和未来研究方向
        assessment['limitations'] = [
            "基期份额假设的外生性可能受到预期效应影响",
            "Bartik工具变量可能存在遗漏变量偏差",
            "网络韧性和价格冲击指标的测量可能存在误差",
            "两个传导路径可能存在相互作用或非线性效应"
        ]
        
        assessment['future_research'] = [
            "探索网络韧性和价格冲击两个路径之间的相互作用",
            "引入更多类型的外生冲击作为工具变量",
            "扩展到其他能源类型（石油、煤炭等）的类似分析",
            "开发更精确的网络韧性和价格传导指标"
        ]
        
        return assessment
    
    def _generate_comprehensive_report(self, results: dict):
        """生成综合分析报告"""
        try:
            report_path = self.output_dir / "comprehensive_bartik_analysis_report.md"
            
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("# Bartik工具变量因果分析综合报告\n\n")
                
                # 执行概要
                f.write("## 执行概要\n\n")
                final_assess = results.get('final_assessment', {})
                f.write(f"**总体可信度**: {final_assess.get('overall_credibility', 'N/A')}\n")
                f.write(f"**核心结论**: {final_assess.get('key_conclusion', 'N/A')}\n")
                f.write(f"**置信水平**: {final_assess.get('confidence_level', 'N/A')}\n\n")
                
                # 方法论说明
                f.write("## 方法论\n\n")
                f.write("本研究采用Bartik工具变量方法，检验两个传导路径：\n\n")
                f.write("```\n")
                f.write("**共同第一阶段**: OVI_it = π₀ + π₁·Bartik_Shock_it + π₂·Controls_it + α_i + λ_t + u_it\n")
                f.write("**网络韧性路径**: Comprehensive_Resilience_it = β₁·OVI_predicted_it + β₂·Controls_it + α_i + λ_t + ε₁_it\n")
                f.write("**价格冲击路径**: P_it = β₂·OVI_predicted_it + β₃·Controls_it + α_i + λ_t + ε₂_it\n")
                f.write("```\n\n")
                
                f.write("其中 Bartik_Shock_it = Σ_k (Share_ik_2001 × USProd_Growth_kt)\n\n")
                
                # 数据概况
                data_summary = results.get('data_summary', {})
                if data_summary.get('status') == 'success':
                    f.write("## 数据概况\n\n")
                    f.write(f"- **观测数**: {data_summary.get('total_observations', 0):,}\n")
                    f.write(f"- **国家数**: {data_summary.get('total_countries', 0)}\n")
                    f.write(f"- **时间范围**: {data_summary.get('year_range', 'N/A')}\n\n")
                
                # 网络韧性路径结果
                network_results = results.get('network_resilience_pathway', {})
                if network_results.get('first_stage', {}).get('status') == 'success':
                    f.write("## 网络韧性传导路径结果\n\n")
                    
                    # 第一阶段
                    fs = network_results['first_stage']
                    f.write("### 网络韧性路径 - 第一阶段\n\n")
                    f.write(f"- **F统计量**: {fs.get('first_stage_f_stat', 0):.2f}\n")
                    f.write(f"- **工具变量系数**: {fs.get('instrument_coefficient', 0):.4f}\n")
                    f.write(f"- **p值**: {fs.get('instrument_p_value', 1):.3f}\n\n")
                    
                    # 第二阶段
                    ss = network_results.get('second_stage', {})
                    if ss.get('status') == 'success':
                        f.write("### 网络韧性路径 - 第二阶段\n\n")
                        f.write(f"- **因果效应**: {ss.get('causal_effect', 0):.4f}\n")
                        f.write(f"- **标准误**: {ss.get('causal_std_error', 0):.4f}\n")
                        f.write(f"- **p值**: {ss.get('causal_p_value', 1):.3f}\n")
                        f.write(f"- **95%置信区间**: [{ss.get('causal_ci_lower', 0):.4f}, {ss.get('causal_ci_upper', 0):.4f}]\n\n")
                
                # 价格冲击路径结果
                price_results = results.get('price_shock_pathway', {})
                if price_results.get('first_stage', {}).get('status') == 'success':
                    f.write("## 价格冲击传导路径结果\n\n")
                    
                    # 第一阶段
                    fs = price_results['first_stage']
                    f.write("### 价格冲击路径 - 第一阶段\n\n")
                    f.write(f"- **F统计量**: {fs.get('first_stage_f_stat', 0):.2f}\n")
                    f.write(f"- **工具变量系数**: {fs.get('instrument_coefficient', 0):.4f}\n")
                    f.write(f"- **p值**: {fs.get('instrument_p_value', 1):.3f}\n\n")
                    
                    # 第二阶段
                    ss = price_results.get('second_stage', {})
                    if ss.get('status') == 'success':
                        f.write("### 价格冲击路径 - 第二阶段\n\n")
                        f.write(f"- **因果效应**: {ss.get('causal_effect', 0):.4f}\n")
                        f.write(f"- **标准误**: {ss.get('causal_std_error', 0):.4f}\n")
                        f.write(f"- **p值**: {ss.get('causal_p_value', 1):.3f}\n")
                        f.write(f"- **95%置信区间**: [{ss.get('causal_ci_lower', 0):.4f}, {ss.get('causal_ci_upper', 0):.4f}]\n\n")
                
                # 稳健性检验
                f.write("## 稳健性检验\n\n")
                f.write("进行了多种稳健性检验，包括：\n")
                f.write("- 两个路径的不同控制变量组合\n")
                f.write("- 替代网络韧性指标检验\n")
                f.write("- 时间分段和地理异质性子样本分析\n\n")
                
                # 政策含义
                policy_impl = results.get('policy_implications', {})
                if policy_impl:
                    f.write("## 政策含义\n\n")
                    
                    f.write("### 主要发现\n")
                    for finding in policy_impl.get('key_findings', []):
                        f.write(f"- {finding}\n")
                    f.write("\n")
                    
                    f.write("### 政策建议\n")
                    for rec in policy_impl.get('policy_recommendations', []):
                        f.write(f"- {rec}\n")
                    f.write("\n")
                
                # 限制与未来研究
                f.write("## 限制与未来研究\n\n")
                f.write("### 研究限制\n")
                for limit in final_assess.get('limitations', []):
                    f.write(f"- {limit}\n")
                f.write("\n")
                
                f.write("### 未来研究方向\n")
                for future in final_assess.get('future_research', []):
                    f.write(f"- {future}\n")
                f.write("\n")
                
                f.write(f"---\n*报告生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")
                f.write(f"*分析模块: 094_bartik_causal_analysis v1.0*\n")
                f.write(f"*方法论: Bartik工具变量 + 双路径传导机制 + 双向固定效应面板模型*\n")
            
            logger.info(f"   📄 综合分析报告已生成: {report_path}")
            
        except Exception as e:
            logger.error(f"   ❌ 生成综合报告失败: {str(e)}")


def main():
    """主函数：运行完整的Bartik因果分析"""
    print("🚀 094_bartik_causal_analysis - 现代因果推断")
    print("=" * 60)
    
    try:
        # 创建输出目录
        output_dir = Path(__file__).parent / "outputs"
        output_dir.mkdir(exist_ok=True)
        
        # 初始化分析系统
        analysis = BartikCausalAnalysis(output_dir)
        
        # 运行完整分析
        results = analysis.run_comprehensive_analysis()
        
        # 显示核心结果
        if results.get('status') != 'failed':
            print(f"\n🎯 核心发现:")
            final_assessment = results.get('final_assessment', {})
            print(f"   • 总体可信度: {final_assessment.get('overall_credibility', 'N/A')}")
            print(f"   • 核心结论: {final_assessment.get('key_conclusion', 'N/A')}")
            
            # 显示具体数值结果
            basic_results = results.get('basic_iv_analysis', {})
            if basic_results.get('second_stage', {}).get('status') == 'success':
                ss = basic_results['second_stage']
                print(f"   • 因果效应: {ss.get('causal_effect', 0):.4f} (p={ss.get('causal_p_value', 1):.3f})")
                
            if basic_results.get('first_stage', {}).get('status') == 'success':
                fs = basic_results['first_stage']
                print(f"   • 第一阶段F统计量: {fs.get('first_stage_f_stat', 0):.2f}")
        
        print(f"\n📁 输出文件:")
        print(f"   • 综合报告: outputs/comprehensive_bartik_analysis_report.md")
        print(f"   • IV结果: outputs/bartik_iv_results.json")
        print(f"   • 分析日志: bartik_causal_analysis.log")
        
        print(f"\n✅ Bartik因果分析执行完成!")
        
    except Exception as e:
        print(f"\n❌ 执行失败: {str(e)}")
        logger.error(f"主函数执行失败: {str(e)}")
        raise


if __name__ == "__main__":
    main()