import json
import networkx as nx
import matplotlib.pyplot as plt
from pyvis.network import Network

TRIPLES_CACHE = './triples_cache.json'

with open(TRIPLES_CACHE) as f:
    all_triples = json.load(f)['triples']

def build_graph(triples):
    G = nx.MultiDiGraph()
    for t in triples:
        subj = t['subject'].strip()
        rel  = t['relation'].strip().upper()
        obj  = t['object'].strip()
        if not subj or not obj:
            continue
        G.add_node(subj)
        G.add_node(obj)
        G.add_edge(subj, obj, relation=rel, source=t.get('source_doc', ''))
    return G

G = build_graph(all_triples)
degree_dict = dict(G.degree())

# === 1. Matplotlib PNG ===
top20_nodes = [n for n, _ in sorted(degree_dict.items(), key=lambda x: x[1], reverse=True)[:20]]
subG = G.subgraph(top20_nodes).copy()

plt.figure(figsize=(18, 13))
pos = nx.spring_layout(subG, seed=42, k=2.5)

node_degrees = [subG.degree(n) for n in subG.nodes()]
max_deg = max(node_degrees) if node_degrees else 1
node_colors = [plt.cm.YlOrRd(d / max_deg) for d in node_degrees]
node_sizes  = [400 + 100 * d for d in node_degrees]

nx.draw_networkx_nodes(subG, pos, node_color=node_colors, node_size=node_sizes, alpha=0.92)
nx.draw_networkx_labels(subG, pos, font_size=9, font_weight='bold')
nx.draw_networkx_edges(subG, pos, edge_color='#666666', arrows=True,
                       arrowsize=15, width=1.0, alpha=0.5,
                       connectionstyle='arc3,rad=0.1')

# Chỉ hiện edge label cho các cạnh không trùng lặp
seen = set()
edge_labels = {}
for u, v, d in subG.edges(data=True):
    key = (u, v)
    if key not in seen:
        edge_labels[key] = d['relation']
        seen.add(key)
nx.draw_networkx_edge_labels(subG, pos, edge_labels=edge_labels,
                              font_size=6, font_color='#222222')

plt.title('Knowledge Graph - Top 20 Entities (EV Sector)', fontsize=15, fontweight='bold', pad=20)
plt.axis('off')
plt.tight_layout()
plt.savefig('knowledge_graph_matplotlib.png', dpi=150, bbox_inches='tight')
plt.close()
print('Đã lưu: knowledge_graph_matplotlib.png')

# === 2. PyVis HTML (top 80 nodes) ===
top80_nodes = {n for n, _ in sorted(degree_dict.items(), key=lambda x: x[1], reverse=True)[:80]}
subG80 = G.subgraph(top80_nodes)

net = Network(height='750px', width='100%', bgcolor='#1a1a2e', font_color='white', directed=True)
net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=150)

deg_map = dict(subG80.degree())
max_d = max(deg_map.values()) if deg_map else 1

for node in subG80.nodes():
    d = deg_map.get(node, 1)
    ratio = d / max_d
    r = int(50 + 205 * ratio)
    g = int(200 - 150 * ratio)
    b = int(200 - 150 * ratio)
    color = f'#{r:02x}{g:02x}{b:02x}'
    net.add_node(node, label=node, color=color, size=10 + 20 * ratio,
                 title=f'{node}\nDegree: {d}')

for u, v, data in subG80.edges(data=True):
    net.add_edge(u, v, label=data.get('relation', ''),
                 title=data.get('relation', ''), color='#aaaaaa', width=1)

net.set_options("""
var options = {
  "edges": {
    "arrows": {"to": {"enabled": true, "scaleFactor": 0.8}},
    "font": {"size": 9, "color": "#cccccc"}
  },
  "physics": {"stabilization": {"iterations": 150}}
}
""")
net.save_graph('knowledge_graph.html')
print('Đã lưu: knowledge_graph.html')

# === 3. Relation distribution chart ===
relation_counts = {}
for t in all_triples:
    rel = t['relation']
    relation_counts[rel] = relation_counts.get(rel, 0) + 1

import pandas as pd
rel_df = pd.DataFrame(list(relation_counts.items()), columns=['Relation', 'Count'])
rel_df = rel_df.sort_values('Count', ascending=False).head(15)

plt.figure(figsize=(13, 5))
colors = plt.cm.Set2.colors
bars = plt.bar(rel_df['Relation'], rel_df['Count'],
               color=[colors[i % len(colors)] for i in range(len(rel_df))])
plt.title('Phân phối các loại quan hệ trong Knowledge Graph', fontsize=13, fontweight='bold')
plt.xlabel('Loại quan hệ')
plt.ylabel('Số lượng')
plt.xticks(rotation=35, ha='right')
for bar, count in zip(bars, rel_df['Count']):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
             str(count), ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('relation_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print('Đã lưu: relation_distribution.png')
print('\nTop 10 quan hệ:')
for _, row in rel_df.head(10).iterrows():
    print(f"  {row['Relation']}: {row['Count']}")
