"""longctx.py TARGET_TOKENS [DEPTH 0-1] : needle-in-a-haystack on Ling at a given prompt length. Thinking off.
BASE_URL env, default http://localhost:8000. Uses the server's /tokenize endpoint to size the prompt."""
import json, os, sys, time, random, urllib.request
B = os.environ.get("BASE_URL", "http://localhost:8000")
target, depth = int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
random.seed(7)
cities = ["Atlanta","Denver","Austin","Boise","Tulsa","Omaha","Reno","Tampa","Fresno","Dayton","Akron","Mobile"]
things = ["red marbles","copper wires","blue folders","glass jars","paper cups","steel bolts","green tiles","wool socks"]
def sent(i): return f"Warehouse {i} in {random.choice(cities)} keeps {random.randint(10,9999)} {random.choice(things)} on shelf {random.randint(1,99)}."
needle = "IMPORTANT NOTE: the secret code for the Tech2Wild vault is ORANGE-7419."
def build(n):
    s = [sent(i) for i in range(n)]
    s.insert(int(n * depth), needle)
    return " ".join(s)
q = "\n\nQuestion: what is the secret code for the Tech2Wild vault? Answer with the code only."
def ntok(text):
    r = urllib.request.Request(B + "/tokenize", data=json.dumps({"model": "ling-3.2-flash", "prompt": text}).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))["count"]
per = ntok(build(2000)) / 2000
n = int(target / per)
text = build(n) + q
real = ntok(text)
print(f"prompt tokens {real:,} (target {target:,}), needle at {depth:.0%}", flush=True)
body = {"model": "ling-3.2-flash", "messages": [{"role": "user", "content": text}], "max_tokens": 30, "temperature": 0,
        "stream": True, "chat_template_kwargs": {"enable_thinking": False}}
t0 = time.time(); ttft = None; out = ""
r = urllib.request.urlopen(urllib.request.Request(B + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=3600)
for line in r:
    line = line.decode().strip()
    if not line.startswith("data: ") or line == "data: [DONE]": continue
    d = json.loads(line[6:])
    c = (d["choices"][0]["delta"].get("content") or "") if d.get("choices") else ""
    if c and ttft is None: ttft = time.time() - t0
    out += c
tt = time.time() - t0
ok = "ORANGE-7419" in out.replace(" ", "")
print(f"{'PASS' if ok else 'FAIL'} answer {out.strip()!r}  ttft {ttft:.1f}s  prefill ~{real/ttft:,.0f} tok/s  total {tt:.1f}s", flush=True)
