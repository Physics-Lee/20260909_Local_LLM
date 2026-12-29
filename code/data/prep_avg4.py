import json, os

# Build aime24 x4 repeats for avg@4 reproduction
T = os.path.expanduser(os.environ.get("BENCH_HOME") or "/home/ubuntu/bench") + "/tasks"
items = [json.loads(l) for l in open(f"{T}/aime24.jsonl", encoding="utf-8")]
with open(f"{T}/aime24_x4.jsonl", "w", encoding="utf-8") as f:
    for it in items:
        for k in range(4):
            r = dict(it); r["id"] = f"{it['id']}-r{k}"
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", len(items) * 4, "tasks")

# Aggregator (run after bench): per-item mean pass rate = avg@4
def aggregate(path):
    d = json.load(open(path))
    from collections import defaultdict
    per = defaultdict(list)
    for r in d["results"]:
        base = r["id"].rsplit("-r", 1)[0] if "-r" in r["id"] else r["id"]
        per[base].append(1 if r["ok"] else 0)
    item_means = [sum(v) / len(v) for v in per.values()]
    print("items:", len(item_means))
    print("avg@4 accuracy: %.3f" % (sum(item_means) / len(item_means)))
    print("any-correct (pass@4): %.3f" % (sum(1 for v in per.values() if sum(v) > 0) / len(per)))

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "agg":
        aggregate(sys.argv[2])
