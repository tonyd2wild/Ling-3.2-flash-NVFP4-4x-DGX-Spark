"""bench.py [BASE_URL] [single|N] : decode speed on Ling-3.2-flash (thinking off, temp 0.7, 512 max tokens).
single = the 4 prompts one at a time; N = N concurrent streams (aggregate tok/s)."""
import json, os, sys, time, urllib.request, threading, statistics
B = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("BASE_URL", "http://localhost:8000")
M = "ling-3.2-flash"
PROMPTS = [
 ("story", "Write a 350-word story about a robot that learns to paint."),
 ("code", "Write a Python function that merges overlapping intervals, with a docstring and 3 tests."),
 ("explain", "Explain how a refrigerator works to a 12-year-old, in about 300 words."),
 ("list", "List 25 creative names for a sneaker store, one per line, each with a one-line reason."),
]
def run(prompt, max_tokens=512, think=False):
    body = {"model": M, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.7, "top_p": 0.95, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(B + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; n = 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            d = json.loads(line[6:])
            if d.get("choices"):
                delta = d["choices"][0].get("delta", {})
                if (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")) and ttft is None: ttft = time.time() - t0
            if d.get("usage"): n = d["usage"]["completion_tokens"]
    t1 = time.time()
    return {"ttft": ttft or 0, "tokens": n, "total": t1 - t0, "decode_tps": (n - 1) / max(1e-6, (t1 - t0 - (ttft or 0)))}
mode = sys.argv[2] if len(sys.argv) > 2 else "single"
if mode == "single":
    res = []
    for name, p in PROMPTS:
        r = run(p); res.append(r)
        print(f"{name:8s} ttft {r['ttft']:.2f}s  {r['tokens']} tok  decode {r['decode_tps']:.1f} tok/s")
    print(f"SINGLE mean decode {statistics.mean(r['decode_tps'] for r in res):.1f} tok/s")
else:
    c = int(mode); out = []; t0 = time.time()
    def w(i): out.append(run(PROMPTS[i % len(PROMPTS)][1]))
    th = [threading.Thread(target=w, args=(i,)) for i in range(c)]
    [t.start() for t in th]; [t.join() for t in th]
    wall = time.time() - t0; tot = sum(r["tokens"] for r in out)
    print(f"CONC {c}: {tot} tok in {wall:.1f}s = {tot/wall:.1f} tok/s aggregate, per-stream decode mean {statistics.mean(r['decode_tps'] for r in out):.1f}")
