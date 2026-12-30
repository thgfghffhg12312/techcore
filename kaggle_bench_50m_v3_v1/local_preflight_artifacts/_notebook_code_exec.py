import json, sys
nb = json.load(open('D:\\coding\\LLM\\techcore\\kaggle_bench_50m_v3_v1\\benchmark_50m_v3_kaggle.ipynb', encoding='utf-8'))
ns = {'__name__': '__main__'}
for i, cell in enumerate([c for c in nb['cells'] if c.get('cell_type') == 'code']):
    code = ''.join(cell.get('source', []))
    exec(compile(code, f'<notebook cell {i}>', 'exec'), ns)
