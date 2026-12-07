"""Load a truncated Ling-3.2-flash model in vLLM, dump greedy outputs + prompt logprobs, time decode.

usage (inside the vLLM image): python3 test_trunc.py MODEL_DIR OUT_JSON GPU_UTIL [eager] [mtp]
"""
import json
import os
import sys
import time

from vllm import LLM, SamplingParams

model, out_path, util = sys.argv[1], sys.argv[2], float(sys.argv[3])
eager = "eager" in sys.argv[4:]
mtp = "mtp" in sys.argv[4:]

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "In 1969, Neil Armstrong became the first person to",
    "Explain the difference between TCP and UDP in one paragraph.",
    "1, 1, 2, 3, 5, 8, 13, 21,",
    "La lluvia en Sevilla es una maravilla porque",
    "Photosynthesis converts light energy into",
    "The quick brown fox jumps over the lazy dog. The quick brown fox",
]

kw = dict(model=model, trust_remote_code=True, max_model_len=4096, max_num_seqs=4,
          gpu_memory_utilization=util, seed=0, enforce_eager=eager)
if mtp:
    kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 3}
t0 = time.time()
llm = LLM(**kw)
t_load = time.time() - t0

sp = SamplingParams(temperature=0.0, max_tokens=48, logprobs=5, prompt_logprobs=5)
res = llm.generate(PROMPTS, sp)
rows = []
for r in res:
    pl = []
    for i, d in enumerate(r.prompt_logprobs or []):
        if d is None:
            pl.append(None)
            continue
        pl.append({str(t): lp.logprob for t, lp in d.items()})
    o = r.outputs[0]
    gl = [{str(t): lp.logprob for t, lp in d.items()} for d in (o.logprobs or [])]
    rows.append({"prompt": r.prompt, "prompt_ids": r.prompt_token_ids, "prompt_logprobs": pl,
                 "gen_ids": list(o.token_ids), "gen_text": o.text, "gen_logprobs": gl})

# single-stream decode timing (256 tokens, greedy, ignore EOS)
sp2 = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)
llm.generate(["Warm up."], SamplingParams(max_tokens=8))
t1 = time.time()
r2 = llm.generate(["Write a long story about a robot that learns to paint."], sp2)
dt = time.time() - t1
ntok = len(r2[0].outputs[0].token_ids)
out = {"model": model, "t_load_s": round(t_load, 1), "decode_tok_s_1stream": round(ntok / dt, 2),
       "decode_tokens": ntok, "eager": eager, "mtp": mtp, "rows": rows}
json.dump(out, open(out_path, "w"))
print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
for r in rows:
    print(repr(r["prompt"][:40]), "->", repr(r["gen_text"][:80]))
os._exit(0)
