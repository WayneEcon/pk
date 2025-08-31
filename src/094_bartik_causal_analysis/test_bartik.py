#!/usr/bin/env python3
"""
简化版Bartik IV分析测试
=======================

直接运行2SLS回归看看结果
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# 添加项目根路径
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

print("🧪 测试Bartik IV分析")
print("=" * 50)

# 1. 测试库导入
print("\n📦 测试库导入...")
try:
    from linearmodels import IV2SLS
    from linearmodels.iv import IVGMM
    import statsmodels.api as sm
    print("✅ 所有库导入成功")
except ImportError as e:
    print(f"❌ 库导入失败: {e}")
    sys.exit(1)

# 2. 加载数据
print("\n📊 加载数据...")
try:
    # Bartik工具变量
    bartik_path = Path(__file__).parent.parent / "08_variable_construction/outputs/bartik_instruments.csv"
    bartik_data = pd.read_csv(bartik_path)
    print(f"✅ Bartik数据: {len(bartik_data)} 行")
    
    # OVI数据
    ovi_path = Path(__file__).parent.parent / "08_variable_construction/outputs/ovi_gas.csv"
    ovi_data = pd.read_csv(ovi_path)
    print(f"✅ OVI数据: {len(ovi_data)} 行")
    
    # 韧性数据  
    resilience_path = Path(__file__).parent.parent / "05_causal_validation/outputs/network_resilience.csv"
    resilience_data = pd.read_csv(resilience_path)
    print(f"✅ 韧性数据: {len(resilience_data)} 行")
    
    # 价格数据
    price_path = Path(__file__).parent.parent / "08_variable_construction/outputs/price_quantity_variables.csv"
    price_data = pd.read_csv(price_path)
    print(f"✅ 价格数据: {len(price_data)} 行")
    
    # 宏观控制变量
    macro_path = Path(__file__).parent.parent / "08_variable_construction/outputs/macro_controls.csv"
    macro_data = pd.read_csv(macro_path)
    print(f"✅ 宏观数据: {len(macro_data)} 行")
    
except Exception as e:
    print(f"❌ 数据加载失败: {e}")
    sys.exit(1)

# 3. 合并数据
print("\n🔗 合并数据...")
try:
    # 合并所有数据
    panel = bartik_data.merge(ovi_data[['country', 'year', 'OVI_LNG_raw']], 
                             on=['country', 'year'], how='left')
    panel = panel.merge(resilience_data[['country', 'year', 'comprehensive_resilience']], 
                       on=['country', 'year'], how='left')
    panel = panel.merge(price_data[['country', 'year', 'P_it']], 
                       on=['country', 'year'], how='left')
    panel = panel.merge(macro_data[['country', 'year', 'log_gdp', 'log_population']], 
                       on=['country', 'year'], how='left')
    
    # 清理数据
    panel = panel.dropna(subset=['bartik_shock', 'OVI_LNG_raw', 'comprehensive_resilience', 'P_it'])
    
    print(f"✅ 面板数据: {len(panel)} 行, {panel['country'].nunique()} 国家")
    print(f"   年份范围: {panel['year'].min()}-{panel['year'].max()}")
    
    # 检查Bartik变异性
    print(f"   Bartik冲击: 均值={panel['bartik_shock'].mean():.6f}, 标准差={panel['bartik_shock'].std():.6f}")
    print(f"   OVI: 均值={panel['OVI_LNG_raw'].mean():.4f}, 标准差={panel['OVI_LNG_raw'].std():.4f}")
    
except Exception as e:
    print(f"❌ 数据合并失败: {e}")
    sys.exit(1)

# 4. 运行2SLS回归 - 网络韧性路径
print("\n🎯 路径1: OVI → 网络韧性")
print("-" * 30)
try:
    if len(panel) < 50:
        print("⚠️ 样本量过小，跳过回归")
    else:
        # 设置面板数据
        panel = panel.set_index(['country', 'year'])
        
        # 运行IV2SLS
        model_resilience = IV2SLS(dependent=panel['comprehensive_resilience'],
                                 exog=panel[['log_gdp', 'log_population']],
                                 endog=panel['OVI_LNG_raw'],
                                 instruments=panel['bartik_shock'])
        
        result_resilience = model_resilience.fit(cov_type='clustered', clusters=panel.index.get_level_values(0))
        
        print("✅ 网络韧性路径结果:")
        print(f"   因果效应: {result_resilience.params['OVI_LNG_raw']:.4f}")
        print(f"   标准误: {result_resilience.std_errors['OVI_LNG_raw']:.4f}")
        print(f"   p值: {result_resilience.pvalues['OVI_LNG_raw']:.4f}")
        
        # 检查第一阶段
        try:
            f_stat = result_resilience.first_stage.f_statistic.stat
            print(f"   第一阶段F统计量: {f_stat:.2f}")
            if f_stat > 10:
                print("   ✅ 工具变量足够强")
            else:
                print("   ⚠️ 工具变量较弱")
        except:
            print("   ⚠️ 无法获取第一阶段F统计量")
            
except Exception as e:
    print(f"❌ 网络韧性回归失败: {e}")

# 5. 运行2SLS回归 - 价格冲击路径  
print("\n💰 路径2: OVI → 价格冲击")
print("-" * 30)
try:
    # 重置面板数据
    panel_price = panel.reset_index().dropna(subset=['P_it']).set_index(['country', 'year'])
    
    if len(panel_price) < 50:
        print("⚠️ 样本量过小，跳过回归")
    else:
        model_price = IV2SLS(dependent=panel_price['P_it'],
                            exog=panel_price[['log_gdp', 'log_population']],
                            endog=panel_price['OVI_LNG_raw'],
                            instruments=panel_price['bartik_shock'])
        
        result_price = model_price.fit(cov_type='clustered', clusters=panel_price.index.get_level_values(0))
        
        print("✅ 价格冲击路径结果:")
        print(f"   因果效应: {result_price.params['OVI_LNG_raw']:.4f}")
        print(f"   标准误: {result_price.std_errors['OVI_LNG_raw']:.4f}") 
        print(f"   p值: {result_price.pvalues['OVI_LNG_raw']:.4f}")
        
        # 检查第一阶段
        try:
            f_stat = result_price.first_stage.f_statistic.stat
            print(f"   第一阶段F统计量: {f_stat:.2f}")
            if f_stat > 10:
                print("   ✅ 工具变量足够强")
            else:
                print("   ⚠️ 工具变量较弱")
        except:
            print("   ⚠️ 无法获取第一阶段F统计量")

except Exception as e:
    print(f"❌ 价格冲击回归失败: {e}")

print("\n🎉 Bartik IV分析测试完成!")