# 网络鲁棒性报告

- 年份范围: 2001–2024
- 节点策略: betweenness, degree, pagerank, random
- 边策略: random, weight

## 平均曲线
![](figures/node_curves_mean.png)

![](figures/edge_curves_mean.png)

![](figures/auc_mean_bar.png)

## 初步观察（占位）
- 定向攻击（度/介数/PageRank）相较随机攻击，巨分量收缩更快。
- 边按权重移除对连通性影响强于随机移除。
- AUC 可作为年度稳健性摘要，便于跨年比较。