#!/usr/bin/env python3
"""
Degree-Strength Correlation Analysis (Assortativity) for Global Energy Trade Network

This script analyzes the correlation between node degree (number of trading partners) 
and node strength (total trade volume) to understand the relationship between 
connectivity and trade intensity in the global energy network.

The degree-strength correlation coefficient ρ measures whether:
- High-degree nodes (many partners) also have high strength (large trade volume)
- ρ ≈ 1: Strong positive correlation (diversified large traders)
- ρ ≈ 0: No correlation (specialized vs. diversified strategies coexist)
- ρ ≈ -1: Negative correlation (concentrated large traders)

For each year (2001, 2007, 2011, 2016, 2020, 2022, 2024):
1. Load network data from edges CSV files
2. Calculate node degrees and strengths
3. Compute Pearson correlation coefficient
4. Export results and generate report

Outputs:
- Correlation analysis table: outputs/degree_strength_correlation.csv
- Analysis report: outputs/degree_strength_correlation_report.md
"""

import pandas as pd
import numpy as np
import networkx as nx
from scipy.stats import pearsonr
import os
from pathlib import Path

# Configuration
SELECTED_YEARS = [2001, 2007, 2011, 2016, 2020, 2022, 2024]
ROOT = Path(__file__).resolve().parents[2]
EDGES_DIR = ROOT / "src" / "02_network_construction" / "outputs" / "networks"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

def load_network_data(year):
    """Load network data for a given year and return NetworkX graph"""
    edges_path = EDGES_DIR / f"edges_{year}.csv"
    if not edges_path.exists():
        raise FileNotFoundError(f"Network data not found for {year}: {edges_path}")
    
    df = pd.read_csv(edges_path)
    
    # Normalize column names
    cols = {c.lower(): c for c in df.columns}
    src = cols.get("source", None) or cols.get("exporter") or "source"
    tgt = cols.get("target", None) or cols.get("importer") or "target"
    w = cols.get("weight", None) or cols.get("value_usd") or "weight"
    
    df_clean = df.rename(columns={src: "source", tgt: "target", w: "weight"})[["source", "target", "weight"]]
    
    # Create undirected weighted graph
    G = nx.Graph()
    for _, row in df_clean.iterrows():
        if row['weight'] > 0:
            if G.has_edge(row['source'], row['target']):
                G[row['source']][row['target']]['weight'] += row['weight']
            else:
                G.add_edge(row['source'], row['target'], weight=row['weight'])
    
    return G

def calculate_degree_strength_correlation(G, year):
    """Calculate degree-strength correlation for a given network"""
    
    # Calculate degrees (number of trading partners)
    degrees = dict(G.degree())
    
    # Calculate strengths (total trade volume)
    strengths = dict(G.degree(weight='weight'))
    
    # Extract values for correlation analysis
    nodes = list(G.nodes())
    degree_values = [degrees[node] for node in nodes]
    strength_values = [strengths[node] for node in nodes]
    
    # Calculate Pearson correlation coefficient
    if len(degree_values) < 2:
        return None, None, None, None
    
    correlation, p_value = pearsonr(degree_values, strength_values)
    
    # Calculate additional statistics
    stats = {
        'year': year,
        'nodes': len(nodes),
        'edges': G.number_of_edges(),
        'correlation': correlation,
        'p_value': p_value,
        'mean_degree': np.mean(degree_values),
        'std_degree': np.std(degree_values),
        'mean_strength': np.mean(strength_values),
        'std_strength': np.std(strength_values),
        'max_degree': np.max(degree_values),
        'max_strength': np.max(strength_values)
    }
    
    return stats, degree_values, strength_values, nodes

def analyze_all_years():
    """Analyze degree-strength correlation for all selected years"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    results = []
    detailed_data = {}
    
    print("Analyzing degree-strength correlation...")
    print("=" * 50)
    
    for year in SELECTED_YEARS:
        try:
            print(f"Processing {year}...")
            G = load_network_data(year)
            stats, degrees, strengths, nodes = calculate_degree_strength_correlation(G, year)
            
            if stats:
                results.append(stats)
                detailed_data[year] = {
                    'nodes': nodes,
                    'degrees': degrees,
                    'strengths': strengths
                }
                
                print(f"  {year}: ρ = {stats['correlation']:.4f} (p = {stats['p_value']:.4f})")
            else:
                print(f"  {year}: Failed to calculate correlation")
                
        except Exception as e:
            print(f"  {year}: Error - {e}")
    
    return results, detailed_data

def export_results(results):
    """Export correlation analysis results to CSV"""
    if not results:
        print("No results to export")
        return None
    
    df = pd.DataFrame(results)
    
    # Round numerical columns for readability
    numerical_columns = ['correlation', 'p_value', 'mean_degree', 'std_degree', 
                        'mean_strength', 'std_strength', 'max_degree', 'max_strength']
    
    for col in numerical_columns:
        if col in df.columns:
            if col in ['mean_strength', 'std_strength', 'max_strength']:
                df[col] = df[col].apply(lambda x: f"{x:.2e}")  # Scientific notation for large values
            else:
                df[col] = df[col].round(4)
    
    # Export to CSV
    output_path = OUTPUT_DIR / "degree_strength_correlation.csv"
    df.to_csv(output_path, index=False)
    
    print(f"\nResults exported to: {output_path}")
    return output_path, df

def generate_report(results_df):
    """Generate comprehensive markdown report"""
    
    report_content = """# Degree-Strength Correlation Analysis Report

## Overview
This report analyzes the correlation between node degree (number of trading partners) and node strength (total trade volume) in the global energy trade network. This analysis helps understand whether countries with more trading partners also tend to have larger total trade volumes.

## Methodology
1. **Network Construction**: For each year, construct undirected weighted graphs from bilateral energy trade data
2. **Degree Calculation**: Count the number of trading partners for each country
3. **Strength Calculation**: Sum total trade volume (import + export) for each country  
4. **Correlation Analysis**: Compute Pearson correlation coefficient between degree and strength values
5. **Statistical Significance**: Test correlation significance using p-values

## Key Metrics
- **ρ (rho)**: Degree-strength correlation coefficient
- **Interpretation**:
  - ρ ≈ 1.0: Strong positive correlation (diversified large traders dominate)
  - ρ ≈ 0.5-0.8: Moderate positive correlation (mixed strategies)
  - ρ ≈ 0.0: No correlation (specialized vs diversified strategies coexist)
  - ρ < 0: Negative correlation (concentrated large traders)

## Results Summary

"""
    
    # Add main results table
    report_content += "### Annual Correlation Results\n\n"
    report_content += "| Year | Nodes | Edges | Correlation (ρ) | P-value | Significance | Network Characteristics |\n"
    report_content += "|------|-------|-------|----------------|---------|-------------|------------------------|\n"
    
    for _, row in results_df.iterrows():
        significance = "***" if row['p_value'] < 0.001 else "**" if row['p_value'] < 0.01 else "*" if row['p_value'] < 0.05 else "ns"
        
        if row['correlation'] > 0.8:
            network_type = "Highly diversified traders"
        elif row['correlation'] > 0.6:
            network_type = "Moderately diversified traders"
        elif row['correlation'] > 0.4:
            network_type = "Mixed trading strategies"
        else:
            network_type = "Specialized trading patterns"
            
        report_content += f"| {int(row['year'])} | {int(row['nodes'])} | {int(row['edges'])} | "
        report_content += f"{row['correlation']:.4f} | {row['p_value']:.4f} | {significance} | {network_type} |\n"
    
    # Add statistical summary
    mean_rho = results_df['correlation'].mean()
    std_rho = results_df['correlation'].std()
    min_rho = results_df['correlation'].min()
    max_rho = results_df['correlation'].max()
    
    report_content += f"""

### Statistical Summary
- **Mean Correlation**: ρ̄ = {mean_rho:.4f} ± {std_rho:.4f}
- **Range**: {min_rho:.4f} to {max_rho:.4f}
- **Stability**: {'High' if std_rho < 0.05 else 'Moderate' if std_rho < 0.1 else 'Variable'} (σ = {std_rho:.4f})

## Interpretation

### Economic Significance
"""
    
    if mean_rho > 0.7:
        interpretation = """
**Strong Positive Correlation (ρ > 0.7)**:
- The global energy trade network exhibits a strong "Matthew Effect" - countries with more trading partners tend to have significantly larger trade volumes
- This suggests that trade diversification and trade scale are mutually reinforcing
- Large energy trading nations (USA, China, Germany) simultaneously maintain both extensive partner networks and high trade volumes
- Market access and trading capacity appear to be complementary rather than substitutable
"""
    elif mean_rho > 0.5:
        interpretation = """
**Moderate Positive Correlation (0.5 < ρ < 0.7)**:
- The network shows moderate alignment between partner diversity and trade scale
- Some countries may pursue specialized trading strategies (few partners, high volume per partner)
- Others may adopt diversified approaches (many partners, distributed volumes)
- This suggests multiple viable trading strategies coexist in the global energy market
"""
    else:
        interpretation = """
**Weak Correlation (ρ < 0.5)**:
- Limited relationship between number of partners and total trade volume
- Indicates significant heterogeneity in national trading strategies
- Some countries may be highly specialized (concentrate trade with few major partners)
- Others may be broadly diversified (spread trade across many smaller partners)
"""
    
    report_content += interpretation
    
    # Add trend analysis
    if len(results_df) > 1:
        first_rho = results_df.iloc[0]['correlation']
        last_rho = results_df.iloc[-1]['correlation']
        trend = "increasing" if last_rho > first_rho else "decreasing"
        
        report_content += f"""

### Temporal Trends
- **Evolution**: Correlation has been {trend} from {first_rho:.4f} ({int(results_df.iloc[0]['year'])}) to {last_rho:.4f} ({int(results_df.iloc[-1]['year'])})
- **Change**: {abs(last_rho - first_rho):.4f} point {'increase' if last_rho > first_rho else 'decrease'} over the analysis period
"""

    report_content += """

### Policy Implications
1. **Market Strategy**: High correlation suggests that trade diversification and volume expansion are complementary strategies for energy security
2. **Network Position**: Countries seeking to increase energy trade volumes should simultaneously work to expand their partner base
3. **Vulnerability Assessment**: Strong degree-strength correlation implies that major disruptions to highly connected nodes will have disproportionate volume impacts
4. **Development Path**: Emerging energy trading nations may benefit from gradual partner expansion rather than volume concentration strategies

### Methodological Notes
- Correlation analysis uses undirected networks (total trade relationships regardless of direction)
- Node strength includes both import and export volumes
- Statistical significance tested using Pearson correlation with two-tailed p-values
- *p < 0.05, **p < 0.01, ***p < 0.001, ns = not significant

---
*Analysis generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
    
    # Save report
    report_path = OUTPUT_DIR / "degree_strength_correlation_report.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    return report_path

def main():
    """Main execution function"""
    print("Starting Degree-Strength Correlation Analysis...")
    print("=" * 50)
    
    # Analyze all years
    results, detailed_data = analyze_all_years()
    
    if not results:
        print("No results obtained. Please check data availability.")
        return
    
    # Export results
    csv_path, results_df = export_results(results)
    
    # Generate report
    report_path = generate_report(results_df)
    
    print(f"\nAnalysis completed!")
    print(f"Results saved to: {csv_path}")
    print(f"Report saved to: {report_path}")
    
    # Print summary
    print(f"\nSummary:")
    print(f"Average correlation: {results_df['correlation'].mean():.4f}")
    print(f"Range: {results_df['correlation'].min():.4f} to {results_df['correlation'].max():.4f}")
    
    return results_df

if __name__ == "__main__":
    results = main()