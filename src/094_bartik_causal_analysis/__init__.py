"""
094_bartik_causal_analysis - 基于Bartik工具变量的现代因果推断模块

这个模块提供了严格的因果识别工具，用于分析OVI对能源网络韧性的因果效应。
采用Bartik工具变量方法，基于页岩革命的外生技术冲击进行因果推断。

主要组件：
- BartikDataLoader: 数据加载和预处理
- BartikCausalModels: 两阶段最小二乘估计
- BartikCausalAnalysis: 完整分析流程

版本: v1.0
作者: Energy Network Analysis Team
"""

from .data_loader import BartikDataLoader
from .bartik_models import BartikCausalModels
from .main import BartikCausalAnalysis

__version__ = "1.0.0"
__author__ = "Energy Network Analysis Team"

__all__ = [
    "BartikDataLoader",
    "BartikCausalModels", 
    "BartikCausalAnalysis"
]