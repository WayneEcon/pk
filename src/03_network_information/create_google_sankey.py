import pandas as pd
import os
import json
import sys

# --- Configuration ---
DEFAULT_YEARS = [2001, 2007, 2011, 2016, 2020, 2022, 2024]
TOP_N_COUNTRIES_FOR_ID = 5
COMM_DIR = os.path.join(os.path.dirname(__file__), "outputs/community/gephi_clusters")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs/community/alluvial")
HTML_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "google_sankey_final_perfected.html")

# --- Functions ---

def load_all_community_data(years):
    """Loads and concatenates community data for specified years."""
    all_data = []
    for year in years:
        path = os.path.join(COMM_DIR, f"communities_{year}.csv")
        if not os.path.exists(path):
            print(f"Warning: Data file not found for year {year}, skipping.")
            continue
        df = pd.read_csv(path)
        df['year'] = year
        df.rename(columns={
            df.columns[0]: 'country',
            df.columns[1]: 'community_id',
            df.columns[2]: 'strength'
        }, inplace=True)
        all_data.append(df)
    if not all_data:
        raise FileNotFoundError("No community data files were found.")
    return pd.concat(all_data, ignore_index=True)

def get_top_countries_community_label(df_group):
    """For a group of countries in a community, return the top N as a string."""
    top_countries = df_group.sort_values('strength', ascending=False).head(TOP_N_COUNTRIES_FOR_ID)
    return '/'.join(top_countries['country'])

def prepare_sankey_data(df, years):
    """Converts community data into Google Charts Sankey format with descriptive labels."""
    
    community_labels = df.groupby(['year', 'community_id']).apply(get_top_countries_community_label).reset_index(name='community_label')
    
    community_labels['unique_node_id'] = community_labels['year'].astype(str) + ' | ' + community_labels['community_label']
    
    df = pd.merge(df, community_labels, on=['year', 'community_id'])
    
    df_wide = df.pivot(index='country', columns='year', values='unique_node_id')
    
    sankey_links = []
    for i in range(len(years) - 1):
        year_from = years[i]
        year_to = years[i+1]
        
        subset = df_wide[[year_from, year_to]].dropna()
        
        links = subset.groupby([year_from, year_to]).size().reset_index(name='weight')
        
        for _, row in links.iterrows():
            source_node = row[year_from]
            target_node = row[year_to]
            weight = int(row['weight'])
            sankey_links.append([source_node, target_node, weight])
            
    return sankey_links

def create_html_file(sankey_data_json, years):
    """Generates a self-contained HTML file with the Google Sankey Chart and a simulated X-axis."""
    
    title = f"Community Evolution"
    
    year_axis_html = ""
    num_years = len(years)
    if num_years > 1:
        positions = [(i / (num_years - 1)) * 100 for i in range(num_years)]
        positions[0] += 2
        positions[-1] -= 2
        
        year_axis_html = "<div class='year-axis'>"
        for i, year in enumerate(years):
            style = f"left: {positions[i]}%;"
            if i == 0:
                style += " transform: translateX(0%);"
            elif i == num_years -1:
                style += " transform: translateX(-100%);"
            else:
                 style += " transform: translateX(-50%);"

            year_axis_html += f"<div class='year-label' style='{style}'>{year}</div>"
        year_axis_html += "</div>"

    html_template = f"""
<!DOCTYPE html>
<html>
<head>
  <title>Community Evolution Sankey Chart</title>
  <script type="text/javascript" src="https://www.gstatic.com/charts/loader.js"></script>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; padding: 20px; }}
    h1 {{ text-align: center; }}
    .chart-container {{
        position: relative;
        width: 95%;
        margin: 0 auto;
    }}
    #sankey_chart {{
      width: 100%;
      height: 1200px;
    }}
    .year-axis {{
        position: relative;
        width: 100%;
        height: 30px;
        margin-top: 5px;
        border-top: 2px solid #333;
    }}
    .year-label {{
        position: absolute;
        top: 10px;
        font-size: 16px;
        font-weight: bold;
        color: #333;
    }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <div class="chart-container">
    <div id="sankey_chart"></div>
    {year_axis_html}
  </div>

  <script type="text/javascript">
    google.charts.load('current', {{'packages':['sankey']}});
    google.charts.setOnLoadCallback(drawChart);

    function drawChart() {{
      var data = new google.visualization.DataTable();
      data.addColumn('string', 'From');
      data.addColumn('string', 'To');
      data.addColumn('number', 'Weight');
      
      var rawData = {sankey_data_json};
      
      var displayData = rawData.map(function(row) {{
          return [
              row[0].split(' | ')[1],
              row[1].split(' | ')[1],
              row[2]
          ];
      }});

      data.addRows(displayData);

      var options = {{
        height: 1200,
        sankey: {{
          node: {{
            label: {{ 
              fontName: 'Arial',
              fontSize: 12,
              color: '#000',
              bold: false
            }},
            labelPadding: 10,
            nodePadding: 20,
            width: 25
          }},
          link: {{
            colorMode: 'gradient',
            colors: ['#a6cee3', '#1f78b4', '#b2df8a', '#33a02c', '#fb9a99', '#e31a1c', '#fdbf6f', '#ff7f00', '#cab2d6', '#6a3d9a']
          }}
        }}
      }};

      var chart_div = document.getElementById('sankey_chart');
      var chart = new google.visualization.Sankey(chart_div);

      // --- JS Injection to force right-align labels ---
      google.visualization.events.addListener(chart, 'ready', function () {{
        var chart_container = chart_div.getElementsByTagName('svg')[0];
        var nodes = chart_container.getElementsByTagName('rect');
        var labels = chart_container.getElementsByTagName('text');
        
        // The number of labels should match the number of nodes
        if (labels.length === 0 || nodes.length === 0) return;

        // Create a map of label text to the label element
        var labelMap = {{}};
        for (var i = 0; i < labels.length; i++) {{
            if (labels[i].getAttribute('text-anchor') === 'start' || labels[i].getAttribute('text-anchor') === 'end') {{
                labelMap[labels[i].textContent] = labels[i];
            }}
        }}

        // Get unique node labels from the data table to match with elements
        var uniqueNodes = data.getDistinctValues(0).concat(data.getDistinctValues(1));
        uniqueNodes = uniqueNodes.filter((v, i, a) => a.indexOf(v) === i);

        // Find the corresponding rect for each unique node label
        uniqueNodes.forEach(function(nodeLabel) {{
            var labelElement = labelMap[nodeLabel];
            if (!labelElement) return;

            // Find the corresponding rect (node)
            // This is a bit tricky as there's no direct link. We find it by position.
            var labelY = parseFloat(labelElement.getAttribute('y'));
            var correspondingNode = null;
            for (var j = 0; j < nodes.length; j++) {{
                var nodeY = parseFloat(nodes[j].getAttribute('y'));
                var nodeHeight = parseFloat(nodes[j].getAttribute('height'));
                // Check if the label's y is within the node's y range
                if (labelY >= nodeY && labelY <= nodeY + nodeHeight) {{
                    correspondingNode = nodes[j];
                    break;
                }}
            }}

            if (correspondingNode) {{
                var nodeX = parseFloat(correspondingNode.getAttribute('x'));
                var nodeWidth = parseFloat(correspondingNode.getAttribute('width'));
                
                // Force the label to be on the right side of the node
                labelElement.setAttribute('x', nodeX + nodeWidth + 5); // 5px padding
                labelElement.setAttribute('text-anchor', 'start');
            }}
        }});
      }});

      chart.draw(data, options);
    }}
  </script>
</body>
</html>
"""
    return html_template

def main():
    """Main function to run the script."""
    if len(sys.argv) > 1:
        try:
            years = [int(y) for y in sys.argv[1].split(',')]
        except ValueError:
            print("Invalid year format.")
            sys.exit(1)
    else:
        years = DEFAULT_YEARS
    
    years.sort()
    print(f"Processing years: {years}")

    try:
        all_community_data = load_all_community_data(years)
        sankey_links = prepare_sankey_data(all_community_data, years)
        
        if not sankey_links:
            print("No links generated.")
        
        sankey_json = json.dumps(sankey_links, indent=2)
        html_content = create_html_file(sankey_json, years)
        
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(HTML_OUTPUT_PATH, 'w', encoding='utf-8') as f:
            f.write(html_content)
            
        print(f"\\nSuccessfully generated the perfected Sankey Chart!")
        print(f"Output file: {os.path.abspath(HTML_OUTPUT_PATH)}")

    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()