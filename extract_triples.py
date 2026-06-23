import os, json, re, time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

DATASET_DIR = './dataset'
TRIPLES_CACHE = './triples_cache.json'

def load_documents(dataset_dir):
    docs = []
    paths = sorted(Path(dataset_dir).glob('*.txt'), key=lambda p: int(re.search(r'\d+', p.stem).group()))
    for path in paths:
        text = path.read_text(encoding='utf-8')
        title_match = re.search(r'Title:\s*(.+)', text)
        content_match = re.search(r'Full Content:\n(.*)', text, re.DOTALL)
        docs.append({
            'id': path.stem,
            'title': title_match.group(1).strip() if title_match else path.stem,
            'content': content_match.group(1).strip() if content_match else text,
        })
    return docs

def build_prompt(text):
    return (
        "Bạn là một hệ thống trích xuất tri thức. Từ đoạn văn bản dưới đây, "
        "hãy trích xuất các bộ ba quan hệ (Subject, Relation, Object) dưới dạng JSON.\n\n"
        "Các loại quan hệ phổ biến: FOUNDED_BY, FOUNDED_IN, LOCATED_IN, PRODUCES, "
        "PARTNERED_WITH, ACQUIRED_BY, INVESTED_IN, LEADS, COMPETES_WITH, REPORTED, "
        "INCREASED, DECREASED, SELLS, HAS_SHARE, ACHIEVED.\n\n"
        "Chỉ trích xuất thực thể có tên riêng (công ty, người, địa điểm, sản phẩm, số liệu quan trọng).\n"
        'Trả về JSON array, mỗi phần tử có dạng: {"subject": "...", "relation": "...", "object": "..."}\n'
        "Trả về tối đa 15 bộ ba quan trọng nhất. Không giải thích thêm.\n\n"
        "Văn bản:\n" + text
    )

def extract_triples(text, doc_id):
    truncated = text[:3000]
    try:
        response = client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[{'role': 'user', 'content': build_prompt(truncated)}],
            temperature=0,
            max_tokens=1000
        )
        raw = response.choices[0].message.content.strip()
        raw = re.sub(r'^```json\s*|^```\s*|\s*```$', '', raw, flags=re.MULTILINE).strip()
        triples = json.loads(raw)
        for t in triples:
            t['source_doc'] = doc_id
        return triples
    except Exception as e:
        print(f'  Lỗi {doc_id}: {e}')
        return []

documents = load_documents(DATASET_DIR)
all_triples = []

print(f'Bắt đầu trích xuất từ {len(documents)} tài liệu...')
start_time = time.time()
for i, doc in enumerate(documents):
    print(f'  [{i+1}/{len(documents)}] {doc["id"]}...', end=' ', flush=True)
    triples = extract_triples(doc['content'], doc['id'])
    all_triples.extend(triples)
    print(f'{len(triples)} triples')
    time.sleep(0.3)

elapsed = time.time() - start_time
with open(TRIPLES_CACHE, 'w') as f:
    json.dump({'triples': all_triples, 'elapsed': elapsed}, f, indent=2, ensure_ascii=False)

print(f'\nHoàn tất! Tổng: {len(all_triples)} triples trong {elapsed:.1f}s')
print('\n=== VÍ DỤ 10 TRIPLES ĐẦU ===')
for t in all_triples[:10]:
    print(f'  ({t["subject"]}, {t["relation"]}, {t["object"]}) [{t.get("source_doc","")}]')
