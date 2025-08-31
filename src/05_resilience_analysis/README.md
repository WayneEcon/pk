# 05_resilience_analysis - 韧性冲击和风险传导分析

## 模块概述

本模块实现复杂网络分析范式下的韧性冲击和风险传导分析，基于Zhao et al. (2023) R&SER的网络鲁棒性方法。

## 主要功能

### 1. 结构性韧性分析 (resilience_analysis.py)
- **随机删点**: 模拟随机故障，评估网络对偶然冲击的抵抗力
- **定向删点**: 模拟蓄意攻击关键节点，揭示"robust-yet-fragile"特征
- **关键指标**: R_gcc(p), R*, p_0.5

### 2. 风险传导分析 (risk_propagation.py) 
- **线性阈值模型**: 基于进口依赖度的级联失效模拟
- **雪崩分析**: 计算失效规模、传播深度、供应损失
- **网格搜索**: 不同冲击源×风险容忍度的组合分析

### 3. 综合分析管理 (main.py)
- **完整流程**: 串联结构性韧性和风险传导分析
- **可视化**: 生成Fig R1-R3格式的标准化图表
- **报告生成**: 自动生成comprehensive_resilience_report.md

## 文件结构

```
05_resilience_analysis/
├── __init__.py                 # 模块初始化
├── README.md                  # 本文档
├── main.py                    # 主分析脚本
├── resilience_analysis.py     # 结构性韧性分析核心
├── risk_propagation.py        # 风险传导分析核心
└── outputs/                   # 分析结果输出目录
    ├── network_resilience_yearly.csv   # 年度汇总数据(与07模块区分)
    ├── comprehensive_resilience_report.md  # 综合分析报告
    ├── analysis_results.json       # 详细结果JSON
    ├── figures/                     # 可视化图表
    │   ├── fig_robustness_multi_years.png      # Fig R1&R2
    │   ├── fig_robustness_2019_comparison.png  # Fig R3  
    │   ├── fig_risk_heatmap_2019.png           # 风险传导热力图
    │   └── fig_resilience_timeseries.png      # 时间序列
    └── tables/                      # 汇总表格
        ├── table_robustness_summary_by_year.csv
        ├── table_risk_summary_by_year.csv
        └── table_targeted_rank_strength_2019.csv
```

## 使用方法

### 快速开始

```bash
cd src/05_resilience_analysis
python3 main.py
```

### 自定义分析

```python
from main import ResilienceAnalysisManager

# 初始化
manager = ResilienceAnalysisManager("outputs", random_reps=200)

# 运行完整分析
results = manager.run_complete_analysis(
    networks_path="../02_network_construction/outputs/networks/annual_networks_2001_2024.pkl",
    years=[2019, 2020, 2021],  # 可选特定年份
    random_reps=200
)

# 查看结果
print(results['resilience_data'].head())
```

## 核心算法

### 结构性韧性
```
R_gcc(p) = |GCC(V\X_p)| / |V|
R* = ∫[0,1] R_gcc(p) dp
p_0.5 = min{p: R_gcc(p) ≤ 0.5}
```

### 风险传导  
```
若 Σ_i Δm_ij^(t) ≥ α_j·s_j^in ⇒ j在(t+1)失效
雪崩规模 A = 失效节点数 / 总节点数
```

## 输出接口

### network_resilience_yearly.csv字段
- `year`: 年份
- `nodes`, `edges`: 网络规模
- `topological_resilience_random_R_star`: 随机删点鲁棒性指数
- `topological_resilience_targeted_R_star`: 定向删点鲁棒性指数  
- `risk_propagation_max_avalanche`: 最大雪崩规模
- `risk_propagation_max_depth`: 最大传播深度

### 与其他模块的集成
- **输入**: 使用02_network_construction的网络数据（支持DiGraph和DataFrame双重格式）
- **输出**: 生成network_resilience_yearly.csv为年度汇总数据
- **接口说明**: 与07_causal_validation的国家面板数据格式不同，07模块需自行生成country-level面板

## 技术规范

- **随机重复**: 200次(生产)，50次(测试)
- **删点步长**: 5% (p ∈ [0,1], 21个点)
- **风险容忍**: α ∈ {0.1, 0.2, 0.3, 0.4, 0.5}
- **图构建**: 弱连通分量，边权仅用于排序
- **可视化**: 300 DPI, 标准化Fig R1-R3格式