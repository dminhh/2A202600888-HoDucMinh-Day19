import json
import networkx as nx

TRIPLES_CACHE = './triples_cache.json'

with open(TRIPLES_CACHE) as f:
    cache_data = json.load(f)
    all_triples = cache_data['triples']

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

print("=== THỐNG KÊ ĐỒ THỊ ===")
print(f"  Số nodes: {G.number_of_nodes()}")
print(f"  Số edges: {G.number_of_edges()}")
print(f"  Số thành phần liên thông: {nx.number_weakly_connected_components(G)}")

degree_dict = dict(G.degree())
top_nodes = sorted(degree_dict.items(), key=lambda x: x[1], reverse=True)[:10]
print("\nTop 10 nodes (theo bậc):")
for node, deg in top_nodes:
    print(f"  {node}: {deg} kết nối")
