import networkx as nx
import pandas as pd
import numpy as np
import os

def calculate_estrada_heterogeneity(G_undirected):
    """
    Calculates the Estrada heterogeneity index for an undirected graph.
    Formula (A1-4) from the provided text: H = sum(k_i^2) / (2m)
    where k_i is the degree of node i, and m is the number of edges.
    The sum of degrees is equal to 2*m.
    """
    degrees = [d for n, d in G_undirected.degree()]
    sum_of_squares = sum(d**2 for d in degrees)
    sum_of_degrees = sum(degrees)
    
    if sum_of_degrees == 0:
        return 0.0
        
    # The formula is sum(k_i^2) / sum(k_i) which is equivalent to sum(k_i^2) / (2*m)
    heterogeneity = sum_of_squares / sum_of_degrees
    return heterogeneity

def main():
    """
    Main function to calculate network topology metrics for all years from 2001 to 2024.
    """
    years = range(2001, 2025)  # Full range from 2001 to 2024
    network_dir = 'energy_network/src/02_network_construction/outputs/networks'
    output_dir = 'energy_network/src/03_network_information/outputs'
    output_path = os.path.join(output_dir, 'network_topology_evolution_full.csv')

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    results = []

    for year in years:
        print(f"Processing network for the year: {year}")
        gexf_path = os.path.join(network_dir, f'network_{year}.gexf')
        
        if not os.path.exists(gexf_path):
            print(f"Warning: Network file not found for year {year} at {gexf_path}")
            continue

        # Load the directed, weighted graph
        G = nx.read_gexf(gexf_path)
        
        # --- Calculations ---
        num_nodes = G.number_of_nodes()
        num_edges = G.number_of_edges()

        # For metrics requiring an undirected graph
        G_undirected = G.to_undirected()

        # Density (for directed graph)
        density = nx.density(G)

        # Clustering Coefficient (calculated on the undirected version)
        avg_clustering = nx.average_clustering(G_undirected)

        # Shortest Path Length (on the largest weakly connected component's undirected version)
        lwcc_nodes = max(nx.weakly_connected_components(G), key=len)
        G_lwcc = G.subgraph(lwcc_nodes)
        G_lwcc_undirected = G_lwcc.to_undirected()
        avg_shortest_path = nx.average_shortest_path_length(G_lwcc_undirected)

        # Heterogeneity (calculated on the undirected version)
        heterogeneity = calculate_estrada_heterogeneity(G_undirected)

        # Average trade partners (average degree on undirected graph)
        degrees = [d for n, d in G_undirected.degree()]
        avg_trade_partner = np.mean(degrees) if degrees else 0

        # Average trade value (average edge weight)
        weights = [d['weight'] for u, v, d in G.edges(data=True)]
        avg_trade_value = np.mean(weights) if weights else 0

        # Assortativity (degree assortativity on weighted, undirected graph)
        assortativity = nx.degree_assortativity_coefficient(G_undirected, weight='weight')

        results.append({
            'Year': year,
            'Countries': num_nodes,
            'Edges': num_edges,
            'Density': density,
            'Clustering': avg_clustering,
            'Shortest path': avg_shortest_path,
            'Heterogeneity': heterogeneity,
            'Average trade partner': avg_trade_partner,
            'Average trade value': avg_trade_value,
            'Assortativity': assortativity
        })

    # Create and save DataFrame
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False, float_format='%.4f')
    print(f"\nResults saved to {output_path}")
    print("\nTable of results:")
    print(df.to_markdown(index=False))


if __name__ == '__main__':
    main()