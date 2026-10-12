import json, re
from collections import defaultdict

def extract_boxed(text):
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    return m[-1].strip() if m else None

def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace(",", ""))
    return nums[-1] if nums else None

d = json.load(open('/home/ubuntu/bench/results/k2_results/k2_aime24.json'))
items = [json.loads(l) for l in open('/home/ubuntu/bench/tasks/aime24_en.jsonl', encoding='utf-8')]
# match by problem content is unreliable; K2 en used aime24_en (30 items, same order as aime24.jsonl)
ok = sum(1 for r in d['results'] if r['ok'])
print('K2-en AIME24 acc:', round(ok/len(d['results']), 4))
