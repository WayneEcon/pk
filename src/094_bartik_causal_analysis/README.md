# 094_bartik_causal_analysis

## 概述

基于Bartik工具变量的现代因果推断分析模块，用于严格识别OVI对能源网络韧性的因果效应。

## 理论背景

### 核心问题
传统的LP-IRF方法（092/093模块）存在内生性问题，无法进行严格的因果识别。本模块采用Bartik工具变量（shift-share instrument）方法，利用页岩革命这一外生技术冲击来识别因果效应。

### Bartik工具变量构造
```
Bartik_Shock_it = Σ_k (Share_ik_2001 × USProd_Growth_kt)
```

其中：
- `Share_ik_2001`: 国家i在2001年（页岩革命前）对美国能源类别k的进口依赖度
- `USProd_Growth_kt`: 美国在t年能源类别k的产量增长率
- `Bartik_Shock_it`: 国家i在t年受到的外生供给冲击

### 两阶段最小二乘估计
```
第一阶段: OVI_it = π₀ + π₁·Bartik_Shock_it + π₂·Controls_it + α_i + λ_t + u_it
第二阶段: Resilience_it = β₀ + β₁·OVI_predicted_it + β₂·Controls_it + α_i + λ_t + ε_it
```

## 文件结构

```
094_bartik_causal_analysis/
├── README.md                    # 本文档
├── data_loader.py              # 数据加载和预处理
├── bartik_models.py            # 核心2SLS估计模型
├── main.py                     # 主执行脚本
└── outputs/                    # 结果输出目录
    ├── bartik_iv_results.json      # 详细IV结果
    ├── bartik_iv_analysis_report.md # IV分析报告
    └── comprehensive_bartik_analysis_report.md # 综合报告
```

## 依赖要求

### Python包
```bash
pip install pandas numpy scipy statsmodels linearmodels
```

### 数据依赖
需要08_variable_construction模块预先生成：
- `bartik_instruments.csv` - Bartik工具变量
- `ovi_gas.csv` - OVI内生变量
- `macro_controls.csv` - 宏观控制变量

需要05_causal_validation模块预先生成：
- `network_resilience.csv` - 韧性指标（或使用模拟数据）

## 使用方法

### 基础使用
```python
from bartik_causal_analysis.main import BartikCausalAnalysis

# 初始化分析
analysis = BartikCausalAnalysis()

# 运行完整分析
results = analysis.run_comprehensive_analysis()
```

### 命令行使用
```bash
cd src/094_bartik_causal_analysis
python main.py
```

### 自定义分析
```python
from data_loader import BartikDataLoader
from bartik_models import BartikCausalModels

# 加载数据
loader = BartikDataLoader()
panel_data, stats = loader.construct_causal_panel()

# 运行IV分析
model = BartikCausalModels()
results = model.run_full_iv_analysis(
    df=panel_data,
    outcome_var='network_resilience',
    endogenous_var='ovi_gas',
    instrument='bartik_shock',
    controls=['log_gdp', 'log_population', 'distance_to_us']
)
```

## 核心功能

### 1. 数据加载与预处理
- 自动加载所有必需数据源
- 构建平衡因果分析面板
- 数据质量验证和诊断

### 2. 两阶段最小二乘估计
- 第一阶段：工具变量相关性检验
- 第二阶段：因果效应估计
- 双向固定效应控制

### 3. 工具变量诊断
- 弱工具变量检验（F统计量）
- Stock-Yogo临界值比较
- 外生性理论评估

### 4. 稳健性检验
- 不同控制变量组合
- 替代结果变量测试
- 子样本分析

### 5. 异质性分析
- 地理距离异质性
- 发展水平异质性
- 时间异质性

## 结果解读

### 关键指标

#### 第一阶段检验
- **F统计量 > 10**: 工具变量足够强
- **F统计量 > 16.38**: 通过10%最大偏差检验（Stock-Yogo）
- **p值 < 0.05**: 工具变量显著相关

#### 第二阶段结果
- **因果效应**: β₁系数，表示OVI对韧性的因果影响
- **标准误**: 效应估计的精确度
- **95%置信区间**: 效应的可能范围
- **p值**: 统计显著性

#### 整体评估
- **✅ 高置信度因果识别**: F > 10, 效应显著, 稳健性通过
- **⚠️ 中等置信度因果识别**: 部分条件满足，需要更多验证
- **❌ 因果识别存在问题**: 需要改进识别策略

### 经济学解释

#### 正向效应 (β₁ > 0)
- OVI提升显著增强网络韧性
- 支持能源多元化政策
- 每增加1单位OVI，韧性提升β₁单位

#### 负向效应 (β₁ < 0)
- OVI可能降低网络韧性
- 网络复杂性带来新的脆弱性
- 需要重新考虑多元化策略

#### 无显著效应 (p > 0.05)
- 未发现明确的因果关系
- 可能存在测量误差或识别问题
- 需要更多证据支持政策制定

## 与其他模块的关系

### 数据流向
```
08_variable_construction → 094_bartik_causal_analysis
   ↓                          ↓
bartik_instruments.csv → 现代因果推断
ovi_gas.csv           → 严格识别策略
macro_controls.csv    → 政策建议
```

### 方法对比
| 模块 | 方法 | 优势 | 劣势 |
|------|------|------|------|
| 092/093 | LP-IRF | 简单易懂 | 内生性问题 |
| 094 | Bartik IV | 严格因果识别 | 假设要求高 |

### 互补性
- 092/093提供初步证据和机制探索
- 094提供严格的因果识别和政策建议
- 结合使用增强研究的可信度

## 常见问题

### Q1: Bartik工具变量的外生性如何保证？
A: 通过两个条件：
1. 时间外生性：基期份额(2001)早于页岩革命(2008+)
2. 技术外生性：页岩革命主要由技术进步驱动，对个别国家外生

### Q2: 第一阶段F统计量较低怎么办？
A: 
- F < 10：考虑弱工具变量稳健推断方法
- 寻找更强的工具变量
- 增加样本量或改进基期份额测量

### Q3: 结果与092/093模块不一致怎么办？
A: 
- 这是正常现象，因为方法不同
- IV结果更可信（如果工具变量有效）
- 可以将不一致性作为讨论点

### Q4: 如何处理缺失数据？
A: 
- 模块会自动处理缺失值
- 提供数据质量诊断
- 建议优化上游数据收集

## 技术细节

### 面板数据设置
- 双向固定效应：α_i（国家）+ λ_t（年份）
- 聚类标准误：按国家聚类
- 平衡面板：自动处理不平衡

### 统计推断
- 渐近分布理论
- 大样本近似
- 稳健标准误计算

### 诊断检验
- Cragg-Donald统计量（待实现）
- Hansen过度识别检验（如有多个工具变量）
- 内生性检验（Hausman检验）

## 扩展功能

### 计划中的功能
1. **多个工具变量**: 构造不同类型的Bartik冲击
2. **非线性效应**: 允许OVI的非线性影响
3. **动态效应**: 考虑滞后效应和持续性
4. **机制分析**: 分解因果效应的传导机制

### 高级用法
- 自定义工具变量构造
- 特殊样本筛选和权重
- 蒙特卡洛敏感性分析
- Bootstrap置信区间

## 引用和致谢

本模块基于以下理论和方法：
- Bartik, T. J. (1991). "Who benefits from state and local economic development policies?"
- Borusyak, K., Hull, P., & Jaravel, X. (2022). "Quasi-experimental shift-share research designs"
- Goldsmith-Pinkham, P., Sorkin, I., & Swift, H. (2020). "Bartik instruments: What, when, why, and how"

## 版本历史

- v1.0 (2025-01-25): 初始版本，基础Bartik IV功能
- 未来版本将增加更多诊断和稳健性功能

---

*注意：本模块专注于因果推断的严格性。如果工具变量检验不通过，建议使用描述性方法（092/093）或寻找其他识别策略。*