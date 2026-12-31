import json, sys, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

base, model = sys.argv[1], sys.argv[2]
rows = [json.loads(line) for line in open("data/test.jsonl", encoding="utf-8")]

def ask(row):
    body = {"model": model, "temperature": 0, "repeat_penalty": 1.0, "max_tokens": 200,
            "messages": [{"role": "user", "content": row["v"]}]}
    request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    answer = json.load(urllib.request.urlopen(request))["choices"][0]["message"]["content"]
    return row["cat"], answer.strip() == row["a"]

with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(ask, rows))

total, right = Counter(c for c, _ in results), Counter(c for c, ok in results if ok)
for cat in sorted(total, key=lambda c: right[c] / total[c]):
    print(f"{cat:22} {right[cat]}/{total[cat]}")
print(f"TOTAL {sum(right.values())}/{len(rows)}")
