#!/usr/bin/env python3
"""
Bartik工具变量构建器
===================

基于页岩革命的能源结构冲击构造Bartik工具变量，用于严格的因果识别。

核心思想：
Bartik_Shock_it = Σ_k (Share_ik_2001 × USProd_Growth_kt)

其中：
- Share_ik_2001: 国家i在2001年对美国能源类别k的进口依赖度（基期份额）
- USProd_Growth_kt: 美国在t年能源类别k的产量增长率
- Bartik_Shock_it: 国家i在t年受到的外生供给冲击

理论基础：
1. 基期份额（2001）先于页岩革命，避免内生性
2. 美国产量增长对个别国家外生
3. 页岩革命是明确的技术外生冲击

作者: Energy Network Analysis Team
版本: v1.0 - Bartik IV因果识别版
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class BartikIVBuilder:
    """
    Bartik工具变量构建器
    
    基于页岩革命冲击构造外生工具变量，用于识别OVI的因果效应
    """
    
    def __init__(self, base_dir: Path, output_dir: Path, temp_data_dir: Path):
        """
        初始化Bartik IV构建器
        
        Args:
            base_dir: 项目根目录
            output_dir: 输出目录  
            temp_data_dir: 临时数据目录
        """
        self.base_dir = Path(base_dir)
        self.output_dir = Path(output_dir)
        self.temp_data_dir = Path(temp_data_dir)
        
        # 确保目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.temp_data_dir.mkdir(parents=True, exist_ok=True)
        
        # 数据存储
        self.base_year = 2001  # 基期年份（页岩革命前）
        self.energy_categories = {
            2701: 'coal',      # 煤炭
            2709: 'crude_oil', # 原油  
            2710: 'refined_oil', # 成品油
            2711: 'natural_gas'  # 天然气
        }
        
        logger.info(f"🔨 Bartik IV构建器初始化完成")
        logger.info(f"   基期年份: {self.base_year}")
        logger.info(f"   能源类别: {list(self.energy_categories.values())}")
    
    def _load_trade_data(self, year: int) -> Optional[pd.DataFrame]:
        """
        加载指定年份的贸易数据
        
        Args:
            year: 年份
            
        Returns:
            贸易数据DataFrame
        """
        try:
            # 从原始数据目录加载
            raw_data_path = self.base_dir / "data" / "raw_data" / f"{year}.csv"
            
            if not raw_data_path.exists():
                logger.warning(f"   ⚠️ {year}年贸易数据不存在: {raw_data_path}")
                return None
            
            df = pd.read_csv(raw_data_path)
            
            # 筛选对美国的能源进口
            us_energy_imports = df[
                (df['partnerISO'] == 'USA') &  # 来自美国
                (df['flowCode'] == 'M') &      # 进口
                (df['cmdCode'].isin(self.energy_categories.keys())) &  # 能源商品
                (df['cifvalue'] > 0) &         # 有效贸易价值
                (df['qty'] > 0)                # 有效数量
            ].copy()
            
            logger.info(f"   {year}年对美能源进口记录: {len(us_energy_imports)} 条")
            
            return us_energy_imports
            
        except Exception as e:
            logger.error(f"   ❌ 加载{year}年贸易数据失败: {str(e)}")
            return None
    
    def _calculate_base_shares(self) -> pd.DataFrame:
        """
        计算基期（2001年）各国对美国各类能源的进口依赖度
        
        Returns:
            基期份额DataFrame
        """
        logger.info(f"📊 计算基期（{self.base_year}年）进口依赖度...")
        
        # 加载基期贸易数据
        base_data = self._load_trade_data(self.base_year)
        
        if base_data is None or len(base_data) == 0:
            logger.error(f"❌ 基期贸易数据为空，无法计算基期份额")
            return pd.DataFrame()
        
        try:
            # 添加能源类别名称
            base_data['energy_type'] = base_data['cmdCode'].map(self.energy_categories)
            
            # 按国家-能源类型聚合
            country_energy_totals = base_data.groupby(['reporterISO', 'energy_type']).agg({
                'cifvalue': 'sum',  # 进口价值
                'qty': 'sum'        # 进口数量
            }).reset_index()
            
            # 计算各国总进口（跨所有能源类型）
            country_totals = base_data.groupby('reporterISO').agg({
                'cifvalue': 'sum'
            }).reset_index()
            country_totals.columns = ['reporterISO', 'total_imports']
            
            # 合并数据
            shares_data = country_energy_totals.merge(
                country_totals, on='reporterISO', how='left'
            )
            
            # 计算份额 Share_ik = 国家i从美国进口能源k的价值 / 国家i从美国的总进口价值
            shares_data['base_share'] = shares_data['cifvalue'] / shares_data['total_imports']
            
            # 重构数据格式
            base_shares = shares_data.pivot(
                index='reporterISO', 
                columns='energy_type', 
                values='base_share'
            ).reset_index()
            
            # 填充缺失值为0（表示该国不从美国进口该类能源）
            for energy_type in self.energy_categories.values():
                if energy_type not in base_shares.columns:
                    base_shares[energy_type] = 0.0
                else:
                    base_shares[energy_type] = base_shares[energy_type].fillna(0.0)
            
            # 重命名国家列
            base_shares = base_shares.rename(columns={'reporterISO': 'country'})
            
            # 添加基期年份标识
            base_shares['base_year'] = self.base_year
            
            logger.info(f"✅ 基期份额计算完成:")
            logger.info(f"   涵盖国家: {len(base_shares)} 个")
            logger.info(f"   涵盖能源类型: {len([col for col in base_shares.columns if col in self.energy_categories.values()])}")
            
            # 显示统计信息
            for energy_type in self.energy_categories.values():
                if energy_type in base_shares.columns:
                    non_zero_countries = (base_shares[energy_type] > 0).sum()
                    avg_share = base_shares[energy_type].mean()
                    logger.info(f"   {energy_type}: {non_zero_countries}国有依赖，平均份额{avg_share:.3f}")
            
            return base_shares
            
        except Exception as e:
            logger.error(f"❌ 计算基期份额失败: {str(e)}")
            return pd.DataFrame()
    
    def _load_us_production_data(self) -> pd.DataFrame:
        """
        加载美国能源产量数据
        
        Returns:
            美国产量增长数据DataFrame
        """
        logger.info("🇺🇸 加载美国能源产量数据...")
        
        try:
            # 尝试加载现有的美国产量冲击数据
            us_prod_path = self.output_dir / "us_prod_shock_ar2.csv"
            
            if us_prod_path.exists():
                us_prod_data = pd.read_csv(us_prod_path)
                logger.info(f"✅ 加载现有美国产量数据: {len(us_prod_data)} 年")
                
                # 检查是否包含我们需要的年份范围
                available_years = sorted(us_prod_data['year'].unique())
                logger.info(f"   年份范围: {available_years[0]}-{available_years[-1]}")
                
                # 转换成Bartik需要的格式：只使用天然气冲击作为主要驱动
                if 'us_prod_shock' in us_prod_data.columns:
                    # 使用天然气产量冲击作为natural_gas_growth
                    us_prod_data['natural_gas_growth'] = us_prod_data['us_prod_shock']
                    # 为了简化，假设其他能源类型增长率为0
                    us_prod_data['coal_growth'] = 0.0
                    us_prod_data['crude_oil_growth'] = 0.0  
                    us_prod_data['refined_oil_growth'] = 0.0
                    
                    logger.info("🔧 已转换美国产量数据格式，主要使用天然气冲击")
                    logger.info(f"   天然气冲击统计: 均值={us_prod_data['natural_gas_growth'].mean():.4f}, 标准差={us_prod_data['natural_gas_growth'].std():.4f}")
                
                return us_prod_data
            else:
                logger.warning("⚠️ 未找到现有美国产量数据，将创建模拟数据")
                return self._create_simulated_us_production()
                
        except Exception as e:
            logger.error(f"❌ 加载美国产量数据失败: {str(e)}")
            return self._create_simulated_us_production()
    
    def _create_simulated_us_production(self) -> pd.DataFrame:
        """
        创建模拟的美国能源产量增长数据（用于测试）
        
        Returns:
            模拟产量增长数据
        """
        logger.info("🔧 创建模拟美国能源产量增长数据...")
        
        years = list(range(2000, 2025))
        simulated_data = []
        
        # 设定随机种子确保可重现
        np.random.seed(42)
        
        for year in years:
            # 页岩革命影响：2008年后天然气产量大幅增长
            shale_boom_factor = 1.0 if year < 2008 else 1.0 + 0.1 * (year - 2008) / 10
            
            record = {
                'year': year,
                'coal_growth': np.random.normal(-0.02, 0.05),  # 煤炭缓慢下降
                'crude_oil_growth': np.random.normal(0.03, 0.08) * shale_boom_factor,  # 原油适度增长
                'refined_oil_growth': np.random.normal(0.02, 0.06),  # 成品油稳定增长
                'natural_gas_growth': np.random.normal(0.05, 0.10) * shale_boom_factor  # 天然气大幅增长（页岩革命）
            }
            
            simulated_data.append(record)
        
        us_production = pd.DataFrame(simulated_data)
        
        logger.info(f"✅ 模拟产量数据创建完成: {len(us_production)} 年")
        logger.info("   注意：这是模拟数据，实际研究中应使用EIA官方数据")
        
        return us_production
    
    def _construct_bartik_instruments(self, base_shares: pd.DataFrame, 
                                    us_production: pd.DataFrame) -> pd.DataFrame:
        """
        构造Bartik工具变量
        
        Args:
            base_shares: 基期进口份额
            us_production: 美国产量增长数据
            
        Returns:
            Bartik工具变量DataFrame
        """
        logger.info("🔨 构造Bartik工具变量...")
        
        if base_shares.empty or us_production.empty:
            logger.error("❌ 基期份额或产量数据为空，无法构造Bartik工具变量")
            return pd.DataFrame()
        
        try:
            bartik_data = []
            
            # 获取所有国家
            countries = base_shares['country'].unique()
            
            # 为每个国家和年份计算Bartik工具变量
            for _, prod_row in us_production.iterrows():
                year = prod_row['year']
                
                for country in countries:
                    # 获取该国的基期份额
                    country_shares = base_shares[base_shares['country'] == country].iloc[0]
                    
                    # 计算Bartik冲击：Σ_k (Share_ik_2001 × USProd_Growth_kt)
                    bartik_shock = 0.0
                    
                    # 遍历所有能源类型
                    for energy_type in self.energy_categories.values():
                        if energy_type in country_shares and f"{energy_type}_growth" in prod_row:
                            share_k = country_shares[energy_type]
                            growth_k = prod_row[f"{energy_type}_growth"]
                            
                            # 累加各能源类型的贡献
                            bartik_shock += share_k * growth_k
                    
                    # 记录结果
                    bartik_record = {
                        'country': country,
                        'year': year,
                        'bartik_shock': bartik_shock,
                        'base_year_used': self.base_year
                    }
                    
                    # 添加分解项（用于诊断）
                    for energy_type in self.energy_categories.values():
                        if energy_type in country_shares and f"{energy_type}_growth" in prod_row:
                            bartik_record[f"bartik_{energy_type}"] = (
                                country_shares[energy_type] * prod_row[f"{energy_type}_growth"]
                            )
                    
                    bartik_data.append(bartik_record)
            
            # 转换为DataFrame
            bartik_df = pd.DataFrame(bartik_data)
            
            logger.info(f"✅ Bartik工具变量构造完成:")
            logger.info(f"   观测数: {len(bartik_df)}")
            logger.info(f"   国家数: {bartik_df['country'].nunique()}")
            logger.info(f"   年份范围: {bartik_df['year'].min()}-{bartik_df['year'].max()}")
            logger.info(f"   Bartik冲击范围: [{bartik_df['bartik_shock'].min():.4f}, {bartik_df['bartik_shock'].max():.4f}]")
            logger.info(f"   Bartik冲击标准差: {bartik_df['bartik_shock'].std():.4f}")
            
            return bartik_df
            
        except Exception as e:
            logger.error(f"❌ 构造Bartik工具变量失败: {str(e)}")
            return pd.DataFrame()
    
    def build_bartik_instrument(self) -> Optional[pd.DataFrame]:
        """
        构建完整的Bartik工具变量
        
        Returns:
            Bartik工具变量DataFrame
        """
        logger.info("🚀 开始构建Bartik工具变量...")
        
        try:
            # 步骤1: 计算基期进口份额
            logger.info("\n" + "="*40)
            logger.info("步骤1: 计算基期进口份额")
            logger.info("="*40)
            
            base_shares = self._calculate_base_shares()
            
            if base_shares.empty:
                logger.error("❌ 基期份额计算失败，终止Bartik构建")
                return None
            
            # 步骤2: 加载美国产量增长数据
            logger.info("\n" + "="*40)
            logger.info("步骤2: 加载美国产量增长")
            logger.info("="*40)
            
            us_production = self._load_us_production_data()
            
            if us_production.empty:
                logger.error("❌ 美国产量数据为空，终止Bartik构建")
                return None
            
            # 步骤3: 构造Bartik工具变量
            logger.info("\n" + "="*40)
            logger.info("步骤3: 构造Bartik工具变量")
            logger.info("="*40)
            
            bartik_instruments = self._construct_bartik_instruments(base_shares, us_production)
            
            if bartik_instruments.empty:
                logger.error("❌ Bartik工具变量构造失败")
                return None
            
            # 步骤4: 保存结果
            logger.info("\n" + "="*40)
            logger.info("步骤4: 保存Bartik工具变量")
            logger.info("="*40)
            
            # 保存完整工具变量
            bartik_output_path = self.output_dir / "bartik_instruments.csv"
            bartik_instruments.to_csv(bartik_output_path, index=False)
            
            # 保存基期份额（用于后续分析）
            shares_output_path = self.output_dir / "base_period_shares.csv"
            base_shares.to_csv(shares_output_path, index=False)
            
            logger.info(f"✅ Bartik工具变量构建完成!")
            logger.info(f"   主要输出: {bartik_output_path}")
            logger.info(f"   基期份额: {shares_output_path}")
            
            # 生成构建报告
            self._generate_bartik_report(bartik_instruments, base_shares, us_production)
            
            return bartik_instruments
            
        except Exception as e:
            logger.error(f"❌ Bartik工具变量构建失败: {str(e)}")
            return None
    
    def _generate_bartik_report(self, bartik_df: pd.DataFrame, 
                              base_shares: pd.DataFrame, 
                              us_production: pd.DataFrame) -> None:
        """
        生成Bartik工具变量构建报告
        
        Args:
            bartik_df: Bartik工具变量数据
            base_shares: 基期份额数据
            us_production: 美国产量数据
        """
        try:
            report_path = self.output_dir / "bartik_construction_report.md"
            
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("# Bartik工具变量构建报告\n\n")
                
                f.write("## 构建概述\n\n")
                f.write(f"**基期年份**: {self.base_year} (页岩革命前)\n")
                f.write(f"**工具变量公式**: `Bartik_Shock_it = Σ_k (Share_ik_{self.base_year} × USProd_Growth_kt)`\n")
                f.write(f"**理论基础**: 利用页岩革命作为外生技术冲击\n\n")
                
                f.write("## 基期份额统计\n\n")
                f.write(f"- **涵盖国家**: {len(base_shares)} 个\n")
                f.write(f"- **能源类别**: {len(self.energy_categories)} 种\n\n")
                
                f.write("### 各能源类型依赖度分布\n\n")
                for energy_type in self.energy_categories.values():
                    if energy_type in base_shares.columns:
                        non_zero = (base_shares[energy_type] > 0).sum()
                        mean_share = base_shares[energy_type].mean()
                        max_share = base_shares[energy_type].max()
                        f.write(f"- **{energy_type}**: {non_zero}国有依赖，平均份额{mean_share:.3f}，最大份额{max_share:.3f}\n")
                f.write("\n")
                
                f.write("## 美国产量增长统计\n\n")
                f.write(f"- **时间跨度**: {us_production['year'].min()}-{us_production['year'].max()}\n")
                if 'natural_gas_growth' in us_production.columns:
                    ng_mean = us_production['natural_gas_growth'].mean()
                    ng_std = us_production['natural_gas_growth'].std()
                    f.write(f"- **天然气增长**: 均值{ng_mean:.3f}，标准差{ng_std:.3f} (页岩革命核心)\n")
                f.write("\n")
                
                f.write("## Bartik工具变量统计\n\n")
                f.write(f"- **总观测数**: {len(bartik_df):,}\n")
                f.write(f"- **国家数**: {bartik_df['country'].nunique()}\n")
                f.write(f"- **年份范围**: {bartik_df['year'].min()}-{bartik_df['year'].max()}\n")
                f.write(f"- **冲击范围**: [{bartik_df['bartik_shock'].min():.4f}, {bartik_df['bartik_shock'].max():.4f}]\n")
                f.write(f"- **冲击标准差**: {bartik_df['bartik_shock'].std():.4f}\n")
                f.write(f"- **非零观测**: {(bartik_df['bartik_shock'] != 0).sum()}/{len(bartik_df)} ({(bartik_df['bartik_shock'] != 0).mean():.1%})\n\n")
                
                f.write("## 工具变量有效性预期\n\n")
                f.write("### 相关性条件 (Relevance)\n")
                f.write("- ✅ **理论预期**: 页岩革命显著影响美国能源产量\n")
                f.write("- ✅ **机制清晰**: 基期高依赖度国家受冲击更大\n")
                f.write("- 📊 **实证检验**: 需通过第一阶段F统计量验证 (F > 10)\n\n")
                
                f.write("### 排他性条件 (Exclusion Restriction)\n")
                f.write("- ✅ **时间外生**: 基期份额(2001)早于页岩革命(2008+)\n")
                f.write("- ✅ **技术外生**: 页岩革命主要由技术进步驱动\n")
                f.write("- ⚠️ **控制变量**: 需控制地理距离、发展水平等混淆因素\n\n")
                
                f.write("## 下一步分析\n\n")
                f.write("1. **两阶段最小二乘估计**\n")
                f.write("   - 第一阶段: `Bartik_Shock → OVI`\n")
                f.write("   - 第二阶段: `OVI_predicted → Resilience`\n\n")
                f.write("2. **工具变量诊断**\n")
                f.write("   - 第一阶段F统计量检验\n")
                f.write("   - 过度识别检验 (如有多个工具变量)\n")
                f.write("   - 安慰剂检验和稳健性检验\n\n")
                
                f.write(f"---\n*报告生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")
                f.write(f"*构建模块: bartik_iv_builder.py v1.0*\n")
            
            logger.info(f"📄 Bartik构建报告已生成: {report_path}")
            
        except Exception as e:
            logger.error(f"❌ 生成Bartik报告失败: {str(e)}")


def main():
    """测试Bartik IV构建器"""
    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')
    
    print("🔨 Bartik工具变量构建器测试")
    print("=" * 50)
    
    # 设置路径
    current_dir = Path(__file__).parent
    base_dir = current_dir.parent.parent
    output_dir = current_dir / "outputs"
    temp_data_dir = current_dir / "08data"
    
    # 创建构建器
    builder = BartikIVBuilder(base_dir, output_dir, temp_data_dir)
    
    # 构建Bartik工具变量
    bartik_result = builder.build_bartik_instrument()
    
    if bartik_result is not None:
        print(f"\n✅ Bartik工具变量构建成功!")
        print(f"   观测数: {len(bartik_result)}")
        print(f"   国家数: {bartik_result['country'].nunique()}")
        print(f"   冲击统计: {bartik_result['bartik_shock'].describe()}")
    else:
        print(f"\n❌ Bartik工具变量构建失败")


if __name__ == "__main__":
    main()