"""quality.py : 5 short reasoning checks with thinking on (BASE_URL env, default http://localhost:8000)."""
import json, os, sys, time, urllib.request
B = os.environ.get("BASE_URL", "http://localhost:8000")
Q = [
 ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Give the final answer in cents.", "5"),
 ("How many times does the letter r appear in the word 'strawberry'? Answer with a number.", "3"),
 ("If today is Monday, what day of the week will it be 100 days from today? One word.", "Wednesday"),
 ("A store sells shoes for $160. They are put on sale at 25% off, then an extra 10% off the sale price at checkout. What is the final price in dollars? Number only.", "108"),
 ("What is the capital of Australia? One word.", "Canberra"),
]
ok = 0
for q, a in Q:
    body = {"model": "ling-3.2-flash", "messages": [{"role": "user", "content": q}], "max_tokens": 4096, "temperature": 0.6, "top_p": 0.95}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(B + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=600))
    m = r["choices"][0]["message"]; c = (m.get("content") or "").strip()
    good = a.lower() in c.lower(); ok += good
    print(f"{'PASS' if good else 'FAIL'} [{time.time()-t0:.1f}s, {r['usage']['completion_tokens']} tok, think={'yes' if (m.get('reasoning_content') or m.get('reasoning')) else 'no'}] want {a!r} got {c[-80:]!r}")
print(f"QUALITY {ok}/{len(Q)}")
