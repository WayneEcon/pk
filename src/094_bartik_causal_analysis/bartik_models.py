#!/usr/bin/env python3
"""
094_bartik_causal_analysis 核心模型
==================================

基于Bartik工具变量的两阶段最小二乘估计(2SLS)

核心模型：
第一阶段: OVI_it = π₀ + π₁·Bartik_Shock_it + π₂·Controls_it + α_i + λ_t + u_it
第二阶段: Resilience_it = β₀ + β₁·OVI_predicted_it + β₂·Controls_it + α_i + λ_t + ε_it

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

# 计量分析库
try:
    import statsmodels.api as sm
    from statsmodels.formula.api import ols
    from statsmodels.stats.diagnostic import het_white
    from statsmodels.stats.stattools import durbin_watson
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

try:
    from linearmodels import PanelOLS, IV2SLS
    from linearmodels.iv import IVOLS
    HAS_LINEARMODELS = True
except ImportError:
    HAS_LINEARMODELS = False

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

logger = logging.getLogger(__name__)


class BartikCausalModels:
    """
    基于Bartik工具变量的因果推断模型
    """
    
    def __init__(self, output_dir: Optional[Path] = None):
        """
        初始化因果推断模型
        
        Args:
            output_dir: 输出目录
        """
        if output_dir is None:
            self.output_dir = Path("outputs")
        else:
            self.output_dir = Path(output_dir)
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 检查依赖库
        self._check_dependencies()
        
        logger.info("🔬 Bartik因果推断模型初始化完成")
        logger.info(f"   输出目录: {self.output_dir}")
    
    def _check_dependencies(self):
        """检查必要的依赖库"""
        missing_libs = []
        
        if not HAS_STATSMODELS:
            missing_libs.append("statsmodels")
        if not HAS_LINEARMODELS:
            missing_libs.append("linearmodels")
        if not HAS_SCIPY:
            missing_libs.append("scipy")
        
        if missing_libs:
            logger.error(f"❌ 缺少必要库: {missing_libs}")
            logger.error("   请运行: pip install statsmodels linearmodels scipy")
        else:
            logger.info("✅ 所有必要依赖库可用")
    
    def run_first_stage(self, df: pd.DataFrame, endogenous_var: str = 'ovi_gas',
                       instrument: str = 'bartik_shock',
                       controls: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        运行第一阶段回归：工具变量 → 内生变量
        
        Args:
            df: 面板数据
            endogenous_var: 内生变量名（默认OVI）
            instrument: 工具变量名（默认Bartik冲击）
            controls: 控制变量列表
            
        Returns:
            第一阶段结果字典
        """
        logger.info("🔍 运行第一阶段回归（工具变量相关性检验）...")
        
        if not HAS_LINEARMODELS:
            logger.error("❌ 缺少linearmodels库，无法运行面板IV模型")
            return self._create_empty_result("first_stage", "缺少linearmodels库")
        
        try:
            # 数据预处理
            df_clean = self._prepare_regression_data(df, [endogenous_var, instrument], controls)
            
            if df_clean.empty:
                return self._create_empty_result("first_stage", "数据预处理后为空")
            
            # 构建回归方程
            if controls is None:
                controls = []
            
            # 检查可用控制变量
            available_controls = [var for var in controls if var in df_clean.columns]
            
            # 设置面板索引
            df_clean = df_clean.set_index(['country', 'year'])
            
            # 构建解释变量
            exog_vars = [instrument] + available_controls
            exog_data = df_clean[exog_vars]
            
            logger.info(f"   第一阶段方程: {endogenous_var} ~ {' + '.join(exog_vars)} + FE(country) + FE(year)")
            logger.info(f"   样本量: {len(df_clean)} 观测值")
            logger.info(f"   涵盖: {df_clean.index.get_level_values('country').nunique()} 国家, {df_clean.index.get_level_values('year').nunique()} 年份")
            
            # 估计双向固定效应模型
            first_stage_model = PanelOLS(
                dependent=df_clean[endogenous_var],
                exog=exog_data,
                entity_effects=True,    # 国家固定效应
                time_effects=True,      # 年份固定效应
                check_rank=False
            )
            
            first_stage_results = first_stage_model.fit(cov_type='clustered', cluster_entity=True)
            
            # 提取关键统计量
            instrument_coef = first_stage_results.params.get(instrument, np.nan)
            instrument_se = first_stage_results.std_errors.get(instrument, np.nan)
            instrument_pval = first_stage_results.pvalues.get(instrument, 1.0)
            instrument_tstat = first_stage_results.tstats.get(instrument, 0.0)
            
            # 第一阶段F统计量（工具变量相关性检验的核心）
            f_stat = instrument_tstat ** 2  # t²近似F统计量
            f_pval = instrument_pval
            
            # 工具变量有效性判断
            is_relevant = f_stat > 10  # 通用标准：F > 10
            is_significant = instrument_pval < 0.05
            
            result = {
                'stage': 'first_stage',
                'status': 'success',
                'endogenous_variable': endogenous_var,
                'instrument': instrument,
                'sample_size': int(first_stage_results.nobs),
                'r_squared': float(first_stage_results.rsquared),
                'r_squared_within': float(first_stage_results.rsquared_within),
                
                # 核心统计量：工具变量系数
                'instrument_coefficient': float(instrument_coef),
                'instrument_std_error': float(instrument_se),
                'instrument_t_stat': float(instrument_tstat),
                'instrument_p_value': float(instrument_pval),
                
                # 工具变量相关性检验
                'first_stage_f_stat': float(f_stat),
                'first_stage_f_pvalue': float(f_pval),
                'instrument_relevant': bool(is_relevant),
                'instrument_significant': bool(is_significant),
                
                # 完整回归结果
                'full_results_summary': str(first_stage_results.summary),
                'all_coefficients': dict(first_stage_results.params),
                'all_p_values': dict(first_stage_results.pvalues)
            }
            
            # 诊断信息
            if is_relevant and is_significant:
                result['instrument_diagnosis'] = "✅ 工具变量强相关且显著"
                logger.info(f"   ✅ 第一阶段F统计量 = {f_stat:.2f} > 10，工具变量相关性充分")
            elif is_significant:
                result['instrument_diagnosis'] = "⚠️ 工具变量显著但相关性较弱"
                logger.warning(f"   ⚠️ 第一阶段F统计量 = {f_stat:.2f} < 10，工具变量可能较弱")
            else:
                result['instrument_diagnosis'] = "❌ 工具变量不显著"
                logger.error(f"   ❌ 第一阶段F统计量 = {f_stat:.2f}，工具变量无效")
            
            logger.info(f"   第一阶段系数: {instrument_coef:.4f} (SE={instrument_se:.4f}, p={instrument_pval:.3f})")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ 第一阶段回归失败: {str(e)}")
            return self._create_empty_result("first_stage", str(e))
    
    def run_second_stage(self, df: pd.DataFrame, first_stage_results: Dict[str, Any],
                        outcome_var: str = 'network_resilience',
                        endogenous_var: str = 'ovi_gas',
                        controls: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        运行第二阶段回归：预测的内生变量 → 结果变量
        
        Args:
            df: 面板数据
            first_stage_results: 第一阶段结果
            outcome_var: 结果变量名
            endogenous_var: 内生变量名
            controls: 控制变量列表
            
        Returns:
            第二阶段结果字典
        """
        logger.info("🎯 运行第二阶段回归（因果效应估计）...")
        
        if first_stage_results.get('status') != 'success':
            logger.error("❌ 第一阶段失败，无法运行第二阶段")
            return self._create_empty_result("second_stage", "第一阶段失败")
        
        try:
            # 数据预处理
            all_vars = [outcome_var, endogenous_var] + (controls or [])
            df_clean = self._prepare_regression_data(df, all_vars, [])
            
            if df_clean.empty:
                return self._create_empty_result("second_stage", "数据预处理后为空")
            
            # 使用简化的OLS方法估计（因为linearmodels的IV可能过于复杂）
            # 先手动计算第一阶段预测值，再运行第二阶段
            
            # 重新运行第一阶段获得预测值
            df_clean = df_clean.set_index(['country', 'year'])
            
            if controls is None:
                controls = []
            available_controls = [var for var in controls if var in df_clean.columns]
            
            # 第一阶段预测
            exog_vars = ['bartik_shock'] + available_controls
            if 'bartik_shock' in df_clean.columns:
                first_stage_model = PanelOLS(
                    dependent=df_clean[endogenous_var],
                    exog=df_clean[exog_vars],
                    entity_effects=True,
                    time_effects=True,
                    check_rank=False
                )
                fs_results = first_stage_model.fit(cov_type='clustered', cluster_entity=True)
                
                # 获取预测值
                ovi_predicted = fs_results.fitted_values
                
                # 第二阶段：使用预测的OVI
                df_clean['ovi_predicted'] = ovi_predicted
                
                second_stage_vars = ['ovi_predicted'] + available_controls
                second_stage_model = PanelOLS(
                    dependent=df_clean[outcome_var],
                    exog=df_clean[second_stage_vars],
                    entity_effects=True,
                    time_effects=True,
                    check_rank=False
                )
                
                ss_results = second_stage_model.fit(cov_type='clustered', cluster_entity=True)
                
                # 提取因果效应
                causal_effect = ss_results.params.get('ovi_predicted', np.nan)
                causal_se = ss_results.std_errors.get('ovi_predicted', np.nan)
                causal_pval = ss_results.pvalues.get('ovi_predicted', 1.0)
                causal_tstat = ss_results.tstats.get('ovi_predicted', 0.0)
                
                # 计算置信区间
                causal_ci_lower = causal_effect - 1.96 * causal_se
                causal_ci_upper = causal_effect + 1.96 * causal_se
                
                result = {
                    'stage': 'second_stage',
                    'status': 'success',
                    'outcome_variable': outcome_var,
                    'endogenous_variable': endogenous_var,
                    'sample_size': int(ss_results.nobs),
                    'r_squared': float(ss_results.rsquared),
                    
                    # 核心因果效应
                    'causal_effect': float(causal_effect),
                    'causal_std_error': float(causal_se),
                    'causal_t_stat': float(causal_tstat),
                    'causal_p_value': float(causal_pval),
                    'causal_ci_lower': float(causal_ci_lower),
                    'causal_ci_upper': float(causal_ci_upper),
                    'causal_significant': bool(causal_pval < 0.05),
                    
                    # 完整结果
                    'full_results_summary': str(ss_results.summary),
                    'all_coefficients': dict(ss_results.params),
                    'all_p_values': dict(ss_results.pvalues)
                }
                
                # 经济学解释
                if causal_pval < 0.05:
                    if causal_effect > 0:
                        interpretation = f"✅ OVI显著提升网络韧性，每增加1单位OVI，韧性提升{causal_effect:.4f}单位"
                    else:
                        interpretation = f"⚠️ OVI显著降低网络韧性，每增加1单位OVI，韧性下降{abs(causal_effect):.4f}单位"
                else:
                    interpretation = "❌ OVI对网络韧性无显著因果效应"
                
                result['economic_interpretation'] = interpretation
                
                logger.info(f"   第二阶段因果效应: {causal_effect:.4f} (SE={causal_se:.4f}, p={causal_pval:.3f})")
                logger.info(f"   经济学解释: {interpretation}")
                
                return result
            else:
                return self._create_empty_result("second_stage", "缺少Bartik工具变量")
                
        except Exception as e:
            logger.error(f"❌ 第二阶段回归失败: {str(e)}")
            return self._create_empty_result("second_stage", str(e))
    
    def run_full_iv_analysis(self, df: pd.DataFrame, 
                            outcome_var: str = 'network_resilience',
                            endogenous_var: str = 'ovi_gas',
                            instrument: str = 'bartik_shock',
                            controls: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        运行完整的IV分析（第一阶段 + 第二阶段 + 诊断）
        
        Args:
            df: 面板数据
            outcome_var: 结果变量
            endogenous_var: 内生变量
            instrument: 工具变量
            controls: 控制变量列表
            
        Returns:
            完整IV分析结果
        """
        logger.info("🚀 运行完整Bartik IV因果分析...")
        logger.info("="*50)
        
        # 默认控制变量
        if controls is None:
            controls = ['log_gdp', 'log_population', 'distance_to_us']
        
        # 第一阶段
        logger.info("\n📊 第一阶段：工具变量相关性")
        logger.info("-" * 30)
        first_stage = self.run_first_stage(df, endogenous_var, instrument, controls)
        
        # 第二阶段
        logger.info("\n🎯 第二阶段：因果效应估计")
        logger.info("-" * 30)
        second_stage = self.run_second_stage(df, first_stage, outcome_var, endogenous_var, controls)
        
        # 综合诊断
        logger.info("\n🔍 IV诊断与稳健性")
        logger.info("-" * 30)
        diagnostics = self._run_iv_diagnostics(first_stage, second_stage)
        
        # 汇总结果
        full_results = {
            'analysis_type': 'bartik_iv_2sls',
            'model_specification': {
                'outcome_variable': outcome_var,
                'endogenous_variable': endogenous_var,
                'instrument': instrument,
                'controls': controls,
                'estimation_method': '2SLS with Two-Way Fixed Effects'
            },
            'first_stage': first_stage,
            'second_stage': second_stage,
            'diagnostics': diagnostics,
            'overall_assessment': self._assess_iv_validity(first_stage, second_stage, diagnostics)
        }
        
        # 保存结果
        self._save_iv_results(full_results)
        
        # 生成报告
        self._generate_iv_report(full_results)
        
        logger.info("\n🎉 完整Bartik IV分析完成!")
        
        return full_results
    
    def _prepare_regression_data(self, df: pd.DataFrame, 
                               required_vars: List[str], 
                               optional_vars: List[str]) -> pd.DataFrame:
        """
        预处理回归数据
        
        Args:
            df: 原始数据
            required_vars: 必需变量
            optional_vars: 可选变量
            
        Returns:
            清洗后的回归数据
        """
        if df.empty:
            return pd.DataFrame()
        
        # 检查必需变量
        missing_required = [var for var in required_vars if var not in df.columns]
        if missing_required:
            logger.error(f"❌ 缺少必需变量: {missing_required}")
            return pd.DataFrame()
        
        # 选择变量
        all_vars = ['country', 'year'] + required_vars
        available_optional = [var for var in optional_vars if var in df.columns]
        all_vars.extend(available_optional)
        
        # 去重
        all_vars = list(dict.fromkeys(all_vars))
        
        df_clean = df[all_vars].copy()
        
        # 移除缺失值
        initial_len = len(df_clean)
        df_clean = df_clean.dropna()
        final_len = len(df_clean)
        
        if final_len < initial_len:
            logger.info(f"   数据清洗: {initial_len} → {final_len} 行 (移除{initial_len-final_len}行缺失值)")
        
        # 基本统计检查
        if final_len < 50:
            logger.warning(f"⚠️ 样本量较小: {final_len} < 50")
        
        return df_clean
    
    def _run_iv_diagnostics(self, first_stage: Dict, second_stage: Dict) -> Dict[str, Any]:
        """
        运行IV诊断检验
        
        Args:
            first_stage: 第一阶段结果
            second_stage: 第二阶段结果
            
        Returns:
            诊断结果字典
        """
        diagnostics = {}
        
        # 工具变量相关性诊断
        if first_stage.get('status') == 'success':
            f_stat = first_stage.get('first_stage_f_stat', 0)
            diagnostics['weak_instrument_test'] = {
                'f_statistic': f_stat,
                'critical_value_10pct': 16.38,  # Stock-Yogo临界值
                'critical_value_15pct': 8.96,
                'critical_value_20pct': 6.66,
                'critical_value_25pct': 5.53,
                'passes_10pct': f_stat > 16.38,
                'passes_15pct': f_stat > 8.96,
                'interpretation': self._interpret_weak_instrument_test(f_stat)
            }
        
        # 工具变量外生性（理论判断）
        diagnostics['exogeneity_assessment'] = {
            'theoretical_justification': "基期份额(2001)先于页岩革命，避免反向因果",
            'timing_exogeneity': "✅ 2001年基期数据早于2008年页岩革命",
            'technology_shock': "✅ 页岩革命主要由技术进步驱动，对个别国家外生",
            'potential_violations': [
                "预期效应：如果国家预期页岩革命并提前调整",
                "遗漏变量：与基期贸易份额和后续韧性都相关的因素"
            ]
        }
        
        # 效应大小评估
        if second_stage.get('status') == 'success':
            causal_effect = second_stage.get('causal_effect', 0)
            diagnostics['effect_size_assessment'] = {
                'causal_coefficient': causal_effect,
                'economic_magnitude': self._assess_economic_magnitude(causal_effect),
                'statistical_significance': second_stage.get('causal_significant', False)
            }
        
        return diagnostics
    
    def _interpret_weak_instrument_test(self, f_stat: float) -> str:
        """解释弱工具变量检验结果"""
        if f_stat > 16.38:
            return "✅ 强工具变量：10%最大偏差可接受"
        elif f_stat > 8.96:
            return "⚠️ 中等强度工具变量：15%最大偏差"
        elif f_stat > 6.66:
            return "⚠️ 较弱工具变量：20%最大偏差"
        elif f_stat > 5.53:
            return "❌ 弱工具变量：25%最大偏差"
        else:
            return "❌ 极弱工具变量：不建议使用"
    
    def _assess_economic_magnitude(self, effect: float) -> str:
        """评估经济效应的大小"""
        abs_effect = abs(effect)
        if abs_effect > 0.1:
            return f"大效应：{abs_effect:.3f} (实际意义重大)"
        elif abs_effect > 0.05:
            return f"中等效应：{abs_effect:.3f} (实际意义中等)"
        elif abs_effect > 0.01:
            return f"小效应：{abs_effect:.3f} (实际意义较小)"
        else:
            return f"微小效应：{abs_effect:.3f} (实际意义有限)"
    
    def _assess_iv_validity(self, first_stage: Dict, second_stage: Dict, diagnostics: Dict) -> Dict[str, Any]:
        """评估IV分析的整体有效性"""
        assessment = {
            'overall_validity': 'pending',
            'key_findings': [],
            'recommendations': []
        }
        
        # 检查第一阶段
        if first_stage.get('instrument_relevant', False):
            assessment['key_findings'].append("✅ 工具变量与内生变量显著相关")
        else:
            assessment['key_findings'].append("❌ 工具变量相关性不足")
            assessment['recommendations'].append("考虑寻找更强的工具变量")
        
        # 检查第二阶段
        if second_stage.get('causal_significant', False):
            causal_effect = second_stage.get('causal_effect', 0)
            direction = "正向" if causal_effect > 0 else "负向"
            assessment['key_findings'].append(f"✅ 发现显著的{direction}因果效应")
        else:
            assessment['key_findings'].append("❌ 未发现显著因果效应")
        
        # 综合评估
        first_ok = first_stage.get('instrument_relevant', False)
        second_ok = second_stage.get('status') == 'success'
        weak_test = diagnostics.get('weak_instrument_test', {}).get('passes_15pct', False)
        
        if first_ok and second_ok and weak_test:
            assessment['overall_validity'] = '✅ 高置信度因果识别'
            assessment['recommendations'].append("结果可用于政策建议")
        elif first_ok and second_ok:
            assessment['overall_validity'] = '⚠️ 中等置信度因果识别'
            assessment['recommendations'].append("需要更多稳健性检验")
        else:
            assessment['overall_validity'] = '❌ 因果识别存在问题'
            assessment['recommendations'].append("需要改进识别策略")
        
        return assessment
    
    def _create_empty_result(self, stage: str, message: str) -> Dict[str, Any]:
        """创建空结果字典"""
        return {
            'stage': stage,
            'status': 'failed',
            'message': message,
            'sample_size': 0
        }
    
    def _save_iv_results(self, results: Dict) -> None:
        """保存IV分析结果"""
        try:
            import json
            
            # 保存JSON结果
            results_path = self.output_dir / "bartik_iv_results.json"
            with open(results_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, default=str)
            
            logger.info(f"   📁 IV结果已保存: {results_path}")
            
        except Exception as e:
            logger.error(f"   ❌ 保存IV结果失败: {str(e)}")
    
    def _generate_iv_report(self, results: Dict) -> None:
        """生成IV分析报告"""
        try:
            report_path = self.output_dir / "bartik_iv_analysis_report.md"
            
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("# Bartik工具变量因果分析报告\n\n")
                
                # 模型设定
                spec = results.get('model_specification', {})
                f.write("## 模型设定\n\n")
                f.write(f"- **结果变量**: {spec.get('outcome_variable', 'N/A')}\n")
                f.write(f"- **内生变量**: {spec.get('endogenous_variable', 'N/A')}\n")
                f.write(f"- **工具变量**: {spec.get('instrument', 'N/A')}\n")
                f.write(f"- **控制变量**: {', '.join(spec.get('controls', []))}\n")
                f.write(f"- **估计方法**: {spec.get('estimation_method', 'N/A')}\n\n")
                
                # 第一阶段结果
                first_stage = results.get('first_stage', {})
                if first_stage.get('status') == 'success':
                    f.write("## 第一阶段结果（工具变量相关性）\n\n")
                    f.write(f"- **样本量**: {first_stage.get('sample_size', 0):,}\n")
                    f.write(f"- **R²**: {first_stage.get('r_squared', 0):.4f}\n")
                    f.write(f"- **工具变量系数**: {first_stage.get('instrument_coefficient', 0):.4f}\n")
                    f.write(f"- **标准误**: {first_stage.get('instrument_std_error', 0):.4f}\n")
                    f.write(f"- **p值**: {first_stage.get('instrument_p_value', 1):.3f}\n")
                    f.write(f"- **第一阶段F统计量**: {first_stage.get('first_stage_f_stat', 0):.2f}\n")
                    f.write(f"- **工具变量评估**: {first_stage.get('instrument_diagnosis', 'N/A')}\n\n")
                
                # 第二阶段结果
                second_stage = results.get('second_stage', {})
                if second_stage.get('status') == 'success':
                    f.write("## 第二阶段结果（因果效应）\n\n")
                    f.write(f"- **因果效应**: {second_stage.get('causal_effect', 0):.4f}\n")
                    f.write(f"- **标准误**: {second_stage.get('causal_std_error', 0):.4f}\n")
                    f.write(f"- **p值**: {second_stage.get('causal_p_value', 1):.3f}\n")
                    f.write(f"- **95%置信区间**: [{second_stage.get('causal_ci_lower', 0):.4f}, {second_stage.get('causal_ci_upper', 0):.4f}]\n")
                    f.write(f"- **经济学解释**: {second_stage.get('economic_interpretation', 'N/A')}\n\n")
                
                # 诊断检验
                diagnostics = results.get('diagnostics', {})
                weak_test = diagnostics.get('weak_instrument_test', {})
                if weak_test:
                    f.write("## 工具变量诊断\n\n")
                    f.write(f"- **弱工具变量检验**: {weak_test.get('interpretation', 'N/A')}\n")
                    f.write(f"- **F统计量**: {weak_test.get('f_statistic', 0):.2f}\n")
                    f.write(f"- **10%偏差临界值**: {weak_test.get('critical_value_10pct', 0):.2f}\n\n")
                
                # 总体评估
                assessment = results.get('overall_assessment', {})
                f.write("## 总体评估\n\n")
                f.write(f"**有效性判断**: {assessment.get('overall_validity', 'N/A')}\n\n")
                
                f.write("**主要发现**:\n")
                for finding in assessment.get('key_findings', []):
                    f.write(f"- {finding}\n")
                f.write("\n")
                
                f.write("**建议**:\n")
                for rec in assessment.get('recommendations', []):
                    f.write(f"- {rec}\n")
                f.write("\n")
                
                f.write(f"---\n*报告生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")
                f.write(f"*分析模块: 094_bartik_causal_analysis v1.0*\n")
            
            logger.info(f"   📄 IV分析报告已生成: {report_path}")
            
        except Exception as e:
            logger.error(f"   ❌ 生成IV报告失败: {str(e)}")


def main():
    """测试Bartik因果推断模型"""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')
    
    print("🔬 Bartik因果推断模型测试")
    print("=" * 50)
    
    # 创建模型
    model = BartikCausalModels()
    
    # 创建测试数据
    np.random.seed(42)
    test_data = pd.DataFrame({
        'country': ['USA', 'CHN', 'DEU'] * 20,
        'year': list(range(2010, 2020)) * 9,
        'bartik_shock': np.random.normal(0, 0.1, 60),
        'ovi_gas': np.random.normal(0.5, 0.2, 60),
        'network_resilience': np.random.normal(0.6, 0.1, 60),
        'log_gdp': np.random.normal(25, 2, 60),
        'log_population': np.random.normal(16, 1, 60),
        'distance_to_us': [0, 8000, 5000] * 20
    })
    
    # 添加因果关系（测试）
    test_data['ovi_gas'] += 0.5 * test_data['bartik_shock'] + np.random.normal(0, 0.1, 60)
    test_data['network_resilience'] += 0.3 * test_data['ovi_gas'] + np.random.normal(0, 0.05, 60)
    
    print("\n🧪 运行完整IV分析...")
    results = model.run_full_iv_analysis(test_data)
    
    print(f"\n📊 分析结果:")
    print(f"   • 总体评估: {results['overall_assessment']['overall_validity']}")
    if results['first_stage']['status'] == 'success':
        print(f"   • 第一阶段F统计量: {results['first_stage']['first_stage_f_stat']:.2f}")
    if results['second_stage']['status'] == 'success':
        print(f"   • 因果效应: {results['second_stage']['causal_effect']:.4f}")
        print(f"   • p值: {results['second_stage']['causal_p_value']:.3f}")
    
    print(f"\n🎉 测试完成!")


if __name__ == "__main__":
    main()