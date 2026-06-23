import os, json, re, time, pickle
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import networkx as nx
import pandas as pd

load_dotenv()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

DATASET_DIR    = './dataset'
TRIPLES_CACHE  = './triples_cache.json'
EMBED_CACHE    = './embeddings_cache.pkl'
RESULTS_CACHE  = './benchmark_results.json'

# ── Load data ──────────────────────────────────────────────
def load_documents(dataset_dir):
    docs = []
    paths = sorted(Path(dataset_dir).glob('*.txt'),
                   key=lambda p: int(re.search(r'\d+', p.stem).group()))
    for path in paths:
        text = path.read_text(encoding='utf-8')
        title_match   = re.search(r'Title:\s*(.+)', text)
        content_match = re.search(r'Full Content:\n(.*)', text, re.DOTALL)
        docs.append({
            'id':      path.stem,
            'title':   title_match.group(1).strip() if title_match else path.stem,
            'content': content_match.group(1).strip() if content_match else text,
        })
    return docs

documents  = load_documents(DATASET_DIR)
all_triples = json.load(open(TRIPLES_CACHE))['triples']

# ── Build graph ────────────────────────────────────────────
G = nx.MultiDiGraph()
for t in all_triples:
    s, r, o = t['subject'].strip(), t['relation'].strip().upper(), t['object'].strip()
    if s and o:
        G.add_edge(s, o, relation=r, source=t.get('source_doc', ''))
print(f'Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges')

# ── Embeddings ─────────────────────────────────────────────
def get_embedding(text):
    res = client.embeddings.create(model='text-embedding-3-small', input=text[:8000])
    return res.data[0].embedding

def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

if Path(EMBED_CACHE).exists():
    print('Load embeddings từ cache...')
    with open(EMBED_CACHE, 'rb') as f:
        embed_index = pickle.load(f)
    print(f'Loaded {len(embed_index)} embeddings.')
else:
    print(f'Tạo embeddings cho {len(documents)} tài liệu...')
    embed_index = []
    for i, doc in enumerate(documents):
        print(f'  [{i+1}/{len(documents)}] {doc["id"]}', flush=True)
        emb = get_embedding(doc['content'])
        embed_index.append({'id': doc['id'], 'title': doc['title'],
                            'content': doc['content'], 'embedding': emb})
        time.sleep(0.2)
    with open(EMBED_CACHE, 'wb') as f:
        pickle.dump(embed_index, f)
    print(f'Đã lưu {len(embed_index)} embeddings.')

# ── Flat RAG ───────────────────────────────────────────────
def flat_rag_answer(question):
    q_emb  = get_embedding(question)
    scores = sorted([(cosine_sim(q_emb, item['embedding']), item) for item in embed_index],
                    key=lambda x: x[0], reverse=True)
    top5   = [item for _, item in scores[:5]]
    context = '\n\n---\n\n'.join(
        f"[{d['id']}] {d['title']}\n{d['content'][:800]}" for d in top5)
    prompt = (f"Dựa vào các tài liệu sau, hãy trả lời câu hỏi một cách chính xác và ngắn gọn.\n\n"
              f"Tài liệu:\n{context}\n\nCâu hỏi: {question}\nTrả lời:")
    res = client.chat.completions.create(
        model='gpt-4o-mini',
        messages=[{'role': 'user', 'content': prompt}],
        temperature=0, max_tokens=500)
    return res.choices[0].message.content.strip()

# ── GraphRAG ───────────────────────────────────────────────
def extract_entities(question):
    prompt = ('Trích xuất các thực thể chính (tên công ty, người, sản phẩm, địa điểm) từ câu hỏi sau.\n'
              'Trả về JSON array các chuỗi. Ví dụ: ["Tesla", "Elon Musk"]\n'
              f'Câu hỏi: {question}')
    try:
        res = client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[{'role': 'user', 'content': prompt}],
            temperature=0, max_tokens=100)
        raw = res.choices[0].message.content.strip()
        raw = re.sub(r'^```json\s*|^```\s*|\s*```$', '', raw, flags=re.MULTILINE).strip()
        return json.loads(raw)
    except:
        return []

def find_nodes(entities):
    all_nodes = list(G.nodes())
    matched = []
    for e in entities:
        el = e.lower()
        for n in all_nodes:
            if el in n.lower() or n.lower() in el:
                matched.append(n)
    return list(set(matched))

def two_hop(seed_nodes):
    edges, visited = [], set(seed_nodes)
    hop1 = set()
    for n in seed_nodes:
        if n not in G: continue
        for u, v, d in G.edges(n, data=True):
            edges.append((u, d['relation'], v)); hop1.add(v)
        for u, v, d in G.in_edges(n, data=True):
            edges.append((u, d['relation'], v)); hop1.add(u)
    visited.update(hop1)
    for n in hop1:
        for u, v, d in G.edges(n, data=True):
            if v not in visited:
                edges.append((u, d['relation'], v))
        for u, v, d in G.in_edges(n, data=True):
            if u not in visited:
                edges.append((u, d['relation'], v))
    return list(set(edges))

def graph_rag_answer(question):
    entities   = extract_entities(question)
    seed_nodes = find_nodes(entities)
    if not seed_nodes:
        return flat_rag_answer(question)
    triples = two_hop(seed_nodes)
    context = ' '.join(f"{s} {r.replace('_',' ').lower()} {o}." for s, r, o in triples)
    prompt  = (f"Dựa vào các quan hệ tri thức sau từ knowledge graph, hãy trả lời câu hỏi một cách chính xác.\n\n"
               f"Tri thức từ Knowledge Graph:\n{context[:3000]}\n\nCâu hỏi: {question}\nTrả lời:")
    res = client.chat.completions.create(
        model='gpt-4o-mini',
        messages=[{'role': 'user', 'content': prompt}],
        temperature=0, max_tokens=500)
    return res.choices[0].message.content.strip()

# ── Benchmark 20 câu ──────────────────────────────────────
QUESTIONS = [
    "Thị phần EV của Tesla trong Q1 2024 là bao nhiêu?",
    "Doanh số EV tại Mỹ trong Q1 2024 là bao nhiêu xe?",
    "Cadillac đạt mức tăng trưởng doanh số EV bao nhiêu % trong Q1 2024?",
    "Giá giao dịch trung bình của EV trong Q1 2024 là bao nhiêu?",
    "Tỷ lệ EV được cho thuê (leasing) trong Q1 2024 là bao nhiêu?",
    "Những hãng xe nào đạt tăng trưởng EV hơn 50% trong Q1 2024?",
    "Sự kiện nào ảnh hưởng đến doanh số Chevy Bolt trong Q1 2024?",
    "Các bang có quy định ZEV có thị phần EV trung bình bao nhiêu?",
    "Khu vực metropolitan nào có tỷ lệ EV cao nhất năm 2020?",
    "Ford đạt mức tăng trưởng EV bao nhiêu trong Q1 2024?",
    "Mối liên hệ giữa chính sách ZEV và sự phát triển thị trường EV là gì?",
    "Cơ sở hạ tầng sạc điện ảnh hưởng thế nào đến tỷ lệ EV?",
    "Tại sao doanh số Tesla giảm nhưng thị trường EV tổng thể vẫn tăng?",
    "So sánh chiến lược của các hãng xe sang (BMW, Cadillac, Mercedes) trong phân khúc EV?",
    "Ưu đãi thuế theo Inflation Reduction Act tác động thế nào đến leasing EV?",
    "Rivian cạnh tranh với những hãng nào trong phân khúc EV?",
    "Trạm sạc công cộng trung bình tại top 10 thành phố EV là bao nhiêu?",
    "Hãng xe nào dẫn đầu doanh số EV non-luxury sau Tesla trong Q1 2024?",
    "Cox Automotive dự báo thị phần EV năm 2024 đạt bao nhiêu?",
    "Số mẫu xe EV tại các bang không có quy định ZEV so với bang có ZEV khác nhau thế nào?",
]

if Path(RESULTS_CACHE).exists():
    print('Load kết quả benchmark từ cache...')
    results = json.load(open(RESULTS_CACHE))
    print(f'Loaded {len(results)} kết quả.')
else:
    print(f'\nChạy benchmark {len(QUESTIONS)} câu hỏi...')
    results = []
    for i, q in enumerate(QUESTIONS):
        print(f'[{i+1}/20] {q[:65]}...')
        flat_ans  = flat_rag_answer(q)
        graph_ans = graph_rag_answer(q)
        results.append({'id': i+1, 'question': q,
                        'flat_rag': flat_ans, 'graph_rag': graph_ans})
        time.sleep(1)
    with open(RESULTS_CACHE, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f'Đã lưu {len(results)} kết quả.')

# ── Xuất CSV ──────────────────────────────────────────────
df = pd.DataFrame(results)
df.to_csv('benchmark_comparison.csv', index=False, encoding='utf-8-sig')
print('\nĐã xuất: benchmark_comparison.csv')

# ── Cost analysis ─────────────────────────────────────────
elapsed = json.load(open(TRIPLES_CACHE)).get('elapsed', 669)
avg_in, avg_out = 800, 200
total_in  = avg_in  * len(documents)
total_out = avg_out * len(documents)
cost = (total_in / 1e6 * 0.15) + (total_out / 1e6 * 0.60)

print('\n' + '='*50)
print('PHÂN TÍCH CHI PHÍ XÂY DỰNG KNOWLEDGE GRAPH')
print('='*50)
print(f'Số tài liệu xử lý     : {len(documents)}')
print(f'Số triples trích xuất : {len(all_triples)}')
print(f'Số nodes              : {G.number_of_nodes()}')
print(f'Số edges              : {G.number_of_edges()}')
print(f'Thời gian indexing    : {elapsed:.1f}s ({elapsed/60:.1f} phút)')
print(f'Ước tính input tokens : ~{total_in:,}')
print(f'Ước tính output tokens: ~{total_out:,}')
print(f'Chi phí ước tính      : ~${cost:.4f} USD (gpt-4o-mini)')

print('\n=== MẪU KẾT QUẢ BENCHMARK (5 câu đầu) ===')
for r in results[:5]:
    print(f"\n[{r['id']}] {r['question']}")
    print(f"  Flat RAG : {r['flat_rag'][:150]}...")
    print(f"  GraphRAG : {r['graph_rag'][:150]}...")
