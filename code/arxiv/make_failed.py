import json
d = json.load(open('/home/ubuntu/bench/results/r_354b_aime24_think32k.json'))
failed = [r for r in d['results'] if not r['ok']]
items = [json.loads(l) for l in open('/home/ubuntu/bench/tasks/aime24.jsonl', encoding='utf-8')]
by_id = {r['id']: r for r in items}
with open('/home/ubuntu/bench/tasks/aime24_failed19.jsonl', 'w', encoding='utf-8') as f:
    for r in failed:
        f.write(json.dumps(by_id[r['id']], ensure_ascii=False) + '\n')
print('failed items:', len(failed))
