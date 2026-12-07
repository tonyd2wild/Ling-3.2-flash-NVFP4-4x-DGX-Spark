"""sweep.py : full speed analysis on Ling-3.2-flash (thinking off, temp 0.7, 512 max tokens).
Part 1: single stream, 8 prompt types x 2 runs. Part 2: concurrency 1/2/4/6/8, 2 rounds each (prompts rotate).
MTP acceptance read from /metrics deltas. Writes sweep_<ts>.json + .md. BASE_URL env, default http://localhost:8000."""
import json, os, sys, time, urllib.request, threading, statistics, re
B = os.environ.get("BASE_URL", "http://localhost:8000"); M = "ling-3.2-flash"
P = [
 ("story", "Write a 350-word story about a robot that learns to paint."),
 ("code", "Write a Python function that merges overlapping intervals, with a docstring and 3 tests."),
 ("explain", "Explain how a refrigerator works to a 12-year-old, in about 300 words."),
 ("list", "List 25 creative names for a sneaker store, one per line, each with a one-line reason."),
 ("math", "Solve step by step: a train leaves at 3:15 PM going 64 mph; a second train leaves the same station at 4:00 PM going 80 mph on the same track. When and where does the second catch the first? Show all work."),
 ("json", "Return a JSON array of 12 fictional sneaker releases. Each item: name, brand, colorway, release_date (YYYY-MM-DD), retail_price (number), sizes (array of numbers). JSON only."),
 ("summary", "Summarize the main causes, key events and consequences of the 1929 stock market crash in about 300 words, as bullet points under three headings."),
 ("translate", "Translate this into Spanish, then French, then German: 'Our store opens at 10 AM on Saturday. The first 50 customers get a free poster, and the drawing winners can pick up their pairs until 4 PM.'"),
]
def metrics():
    t = urllib.request.urlopen(B + "/metrics", timeout=10).read().decode()
    g = lambda k: sum(float(m) for m in re.findall(r"^vllm:%s(?:\{[^}]*\})? ([0-9.e+]+)$" % k, t, re.M))
    return {"drafts": g("spec_decode_num_drafts_total"), "acc": g("spec_decode_num_accepted_tokens_total")}
def acc_len(a, b):
    d = b["drafts"] - a["drafts"]
    return round(1 + (b["acc"] - a["acc"]) / d, 2) if d > 0 else None
def run(prompt):
    body = {"model": M, "messages": [{"role": "user", "content": prompt}], "max_tokens": 512, "temperature": 0.7, "top_p": 0.95,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(B + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; n = 0
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            d = json.loads(line[6:])
            if d.get("choices") and d["choices"][0].get("delta", {}).get("content") and ttft is None: ttft = time.time() - t0
            if d.get("usage"): n = d["usage"]["completion_tokens"]
    t1 = time.time(); ttft = ttft or (t1 - t0)
    return {"ttft": ttft, "tokens": n, "total": t1 - t0, "decode_tps": (n - 1) / max(1e-6, t1 - t0 - ttft)}
res = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "single": [], "conc": []}
run(P[0][1])  # warm-up
print("== single stream", flush=True)
for name, p in P:
    m0 = metrics(); rr = [run(p) for _ in range(2)]; m1 = metrics()
    row = {"prompt": name, "decode_tps": round(statistics.mean(r["decode_tps"] for r in rr), 1),
           "ttft": round(statistics.mean(r["ttft"] for r in rr), 2), "tokens": round(statistics.mean(r["tokens"] for r in rr)),
           "mtp_accept_len": acc_len(m0, m1)}
    res["single"].append(row); print(row, flush=True)
for c in (1, 2, 4, 6, 8):
    rounds = []; m0 = metrics()
    for k in range(2):
        out = []; t0 = time.time()
        th = [threading.Thread(target=lambda i=i: out.append(run(P[(i + k) % len(P)][1]))) for i in range(c)]
        [t.start() for t in th]; [t.join() for t in th]
        wall = time.time() - t0
        rounds.append({"agg": sum(r["tokens"] for r in out) / wall, "per": statistics.mean(r["decode_tps"] for r in out),
                       "ttft": statistics.mean(r["ttft"] for r in out)})
    m1 = metrics()
    row = {"streams": c, "aggregate_tps": round(statistics.mean(r["agg"] for r in rounds), 1),
           "per_stream_tps": round(statistics.mean(r["per"] for r in rounds), 1),
           "ttft": round(statistics.mean(r["ttft"] for r in rounds), 2), "mtp_accept_len": acc_len(m0, m1)}
    res["conc"].append(row); print(row, flush=True)
res["single_mean_tps"] = round(statistics.mean(r["decode_tps"] for r in res["single"]), 1)
ts = time.strftime("%Y%m%d_%H%M")
json.dump(res, open(f"sweep_{ts}.json", "w"), indent=1)
md = ["| prompt | 1-stream tok/s | first token | tokens | MTP accept len |", "|---|---|---|---|---|"]
md += [f"| {r['prompt']} | {r['decode_tps']} | {r['ttft']} s | {r['tokens']} | {r['mtp_accept_len']} |" for r in res["single"]]
md += ["", f"Single-stream mean: {res['single_mean_tps']} tok/s", "",
       "| streams | total tok/s | per stream tok/s | first token | MTP accept len |", "|---|---|---|---|---|"]
md += [f"| {r['streams']} | {r['aggregate_tps']} | {r['per_stream_tps']} | {r['ttft']} s | {r['mtp_accept_len']} |" for r in res["conc"]]
open(f"sweep_{ts}.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
