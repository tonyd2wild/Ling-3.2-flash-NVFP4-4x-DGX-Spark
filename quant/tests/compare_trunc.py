"""Compare two test_trunc.py dumps (A = reference FP8, B = NVFP4).

Teacher-forced on the prompts (prompt_logprobs): top-1 agreement and |dlogprob| of the true next token.
Free-running greedy: tokens matching before the first divergence.
"""
import json
import sys

a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2]))
agree = tot = 0
dlp = []
first_div = []
for ra, rb in zip(a["rows"], b["rows"]):
    assert ra["prompt_ids"] == rb["prompt_ids"]
    ids = ra["prompt_ids"]
    for pos in range(1, len(ids)):
        da, db = ra["prompt_logprobs"][pos], rb["prompt_logprobs"][pos]
        if da is None or db is None:
            continue
        ta = max(da, key=da.get)
        tb = max(db, key=db.get)
        agree += ta == tb
        tot += 1
        t = str(ids[pos])
        if t in da and t in db:
            dlp.append(abs(da[t] - db[t]))
    # generated-token logprob of A's choice under B (where present)
    ga, gb = ra["gen_ids"], rb["gen_ids"]
    n = 0
    for x, y in zip(ga, gb):
        if x != y:
            break
        n += 1
    first_div.append(n)
    for pos, (da, db) in enumerate(zip(ra["gen_logprobs"], rb["gen_logprobs"])):
        if pos >= n:
            break
        ta = max(da, key=da.get)
        tb = max(db, key=db.get)
        agree += ta == tb
        tot += 1
        t = str(ga[pos])
        if t in da and t in db:
            dlp.append(abs(da[t] - db[t]))
print(json.dumps({
    "positions": tot,
    "top1_agreement": round(agree / max(1, tot), 4),
    "mean_abs_dlogprob_true_token": round(sum(dlp) / max(1, len(dlp)), 4),
    "greedy_tokens_before_divergence": first_div,
    "greedy_identical_prompts": sum(1 for r1, r2 in zip(a["rows"], b["rows"]) if r1["gen_ids"] == r2["gen_ids"]),
    "n_prompts": len(a["rows"]),
    "decode_tok_s": [a.get("decode_tok_s_1stream"), b.get("decode_tok_s_1stream")],
}, indent=1))
