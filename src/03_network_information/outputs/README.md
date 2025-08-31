# 03_network_information/outputs 文件说明（简版）

这里包含 03 模块产出的四个核心 CSV 文件。每个文件的来源与用途如下：

- all_information.csv
  - 生成者: `src/03_network_information/__init__.py` 中的 `export_metrics_to_files(...)`
  - 内容: 融合后的综合信息表（年度 × 国家），包含节点信息和对应年度的全局信息（以 `global_` 前缀列合并）
  - 作用: 供 06/07/08 等下游模块直接加载做分析与可视化

- node_centrality_information.csv
  - 生成者: `src/03_network_information/__init__.py` 中的 `export_metrics_to_files(...)`（数据来自 `node_information.py`）
  - 内容: 节点级信息（度/强度/中介/PageRank/特征向量等）按年列出
  - 作用: 做节点层面排名、分布、对比与回归变量输入

- global_network_information.csv
  - 生成者: `src/03_network_information/__init__.py` 中的 `export_metrics_to_files(...)`（数据来自 `global_information.py`）
  - 内容: 全局网络信息（密度、连通性、路径长度、聚类、效率等），按年一行
  - 作用: 作为年度网络整体结构的概览与对照基准

- personalized_pagerank_panel.csv
  - 生成者: `src/03_network_information/personalized_pagerank.py`
  - 内容: 个性化 PageRank 面板（年份 × 国家），包含“美国→他国影响力”和“各国→美国影响力”两列
  - 作用: 提供方向性网络影响力维度，供 07_dli_analysis 等模块增强分析

备注
- 以上文件默认由脚本写入当前目录（`outputs`）。路径可通过脚本参数覆盖。
- JSON 摘要已移除，保持产物简洁；如需摘要，可自行从 CSV 生成。
