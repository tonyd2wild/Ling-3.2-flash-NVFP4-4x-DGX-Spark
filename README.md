# Ling-3.2-flash (NVFP4) on four NVIDIA DGX Spark: vLLM TP4, MTP, 1M context, FP8 KV cache

A tested recipe for serving [inclusionAI/Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash) (560B total parameters, 25B active) across four DGX Spark (GB10) machines at tensor parallel 4, using our NVFP4 build [Tech2wild/Ling-3.2-flash-NVFP4](https://huggingface.co/Tech2wild/Ling-3.2-flash-NVFP4), a vLLM nightly image, the model's built-in MTP layer for speculative decoding, reasoning, tool calling and image input.

**About 32 tok/s for a single stream (8-prompt mean, 26.7 to 41.8) with 1M context and FP8 KV cache, 33.5 tok/s with BF16 KV at 262K, and up to 98 tok/s total with 8 streams. Prefill is slow for now (about 470 tok/s), see Long context.**

Unofficial community recipe, not affiliated with inclusionAI or NVIDIA. This repo holds no weights.

## Results

Four DGX Spark, tensor parallel 4, vLLM nightly `eff4de9` with the patches in `patches/`, `--gpu-memory-utilization 0.80`, `--max-num-seqs 8`, torch.compile + CUDA graphs. Tested 2026-12-07.

| Setup | Single stream | 4 streams (total) | 8 streams (total) | KV pool | Context per request |
|---|---|---|---|---|---|
| **MTP 3, FP8 KV, 1M context** (`launch-tp4-1m-fp8kv.sh`, what we serve) | **32.3 tok/s** (8-prompt sweep mean; 29.7 on the 4-prompt bench) | 64.4 tok/s (sweep) | **97.7 tok/s** (4-prompt bench; 82.3 in the 8-prompt sweep) | **1,775,386 tokens** (1.69 full 1M requests at once) | 1,048,576 |
| MTP 3, BF16 KV (`launch-tp4.sh`) | **33.5 tok/s** (24.3 to 39.7 by prompt) | 65.1 tok/s | 88.0 tok/s | 774,996 tokens (2.96 full 262K requests) | 262,144 |
| MTP off, BF16 KV (`MTP=0 ./launch-tp4.sh`) | 20.0 tok/s | not measured | 81.2 tok/s | 1,162,140 tokens | 262,144 |

- **Single stream by prompt** (MTP 3, BF16 KV): story 24.3, code 39.7, explanation 36.4, list 33.5 tok/s.
- **MTP:** mean acceptance length 2.4 to 2.8 tokens per step (BF16 KV run). One stream runs about 1.7x faster with MTP on than off.
- **Time to first token:** about 0.2 to 0.4 s on short prompts.
- **Checks on the 1M / FP8 KV setup:** `smoke_test.sh` all pass (model list, chat answer 17 x 23 = 391, a `get_weather` tool call, a solid red image named "red"), and `bench/quality.py` 5 of 5 short reasoning questions with thinking on.
- **Boot on the 1M / FP8 KV setup:** weights 212 s, MTP layer second pass 95 s, 78.1 GiB of weights per node, torch.compile 61 s, engine init 208 s. About 16 minutes for the first boot with three nodes reading the weights over NFS from one.

How it was measured: `bench/bench.py`. Four prompts (story, code, explanation, list), up to 512 output tokens, thinking off, temperature 0.7, top_p 0.95, streaming. Single-stream decode speed is (output tokens - 1) / (time after the first token). For N streams, N requests run at once and the total is all output tokens divided by wall time.

On the same 4 prompts, the 1M / FP8 KV setup ran about 11% slower for one stream than BF16 KV at 262K (29.7 vs 33.5 tok/s); over the wider 8-prompt sweep it averages 32.3 tok/s. We have not split how much of the gap comes from the FP8 KV decode kernel (it runs with one pipeline stage on GB10, see below) and how much from the YaRN setting.

## Full speed sweep

<!-- SWEEP RESULTS -->
Setup: MTP 3, FP8 KV, 1M context (`launch-tp4-1m-fp8kv.sh`). `bench/sweep.py`: thinking off, temperature 0.7, top_p 0.95, up to 512 output tokens, two runs per row, MTP acceptance read from vLLM's `/metrics`. Measured 2026-12-07 with light live traffic on the server.

**Single stream, 8 prompt types**

| prompt | 1-stream tok/s | first token | tokens | MTP accept len |
|---|---|---|---|---|
| story | 26.7 | 0.31 s | 510 | 2.04 |
| code | 41.8 | 0.25 s | 512 | 2.83 |
| explain | 27.7 | 0.35 s | 309 | 2.41 |
| list | 30.4 | 0.29 s | 512 | 2.13 |
| math | 34.2 | 0.39 s | 476 | 2.8 |
| json | 35.8 | 0.38 s | 512 | 2.73 |
| summary | 29.0 | 0.33 s | 496 | 2.46 |
| translate | 32.7 | 0.36 s | 182 | 2.86 |

**Single-stream mean: 32.3 tok/s** (26.7 to 41.8 by prompt; code and structured output are fastest because MTP accepts more draft tokens there).

**Concurrent streams** (prompts rotate through the 8 types; some answers are short and finish early, which lowers the total)

| streams | total tok/s | per stream tok/s | first token | MTP accept len |
|---|---|---|---|---|
| 1 | 35.7 | 36.4 | 0.3 s | 2.45 |
| 2 | 43.1 | 25.3 | 0.36 s | 2.59 |
| 4 | 64.4 | 20.1 | 0.51 s | 2.41 |
| 6 | 71.1 | 14.1 | 0.68 s | 2.5 |
| 8 | 82.3 | 13.1 | 0.81 s | 2.45 |

The 4-prompt `bench/bench.py` run gave 97.7 tok/s total with 8 streams; this 8-prompt sweep gives 82.3, because the translate and explanation answers end early and leave streams idle.
<!-- /SWEEP RESULTS -->

## Long context

<!-- LONG CONTEXT -->
Setup: MTP 3, FP8 KV, 1M context. `bench/longctx.py TARGET_TOKENS DEPTH`: a needle sentence hidden in generated filler at the given depth, thinking off, temperature 0, the answer must contain the code.

| target length | prompt tokens | needle depth | result | time to first token | prefill tok/s |
|---|---|---|---|---|---|
| 32K | 31,772 | 50% | PASS (`ORANGE-7419`) | 66.9 s | about 475 |
| 300K | 310,894 | 50% | stopped by us after about 8 minutes, still prefilling | n/a | a few hundred |

**Prefill is the weak spot of this setup today: about 450 to 475 tok/s.** Decode is fine, but a 32K prompt takes about a minute before the first token, and while one long prompt is prefilling, new requests wait behind it. The server accepts 1M-token requests and the KV pool holds 1.78M tokens, but at this prefill speed a full 1M prompt would take far too long to be practical. We are working on it (dense FP8 layers on the Marlin W8A16 fallback, prefix caching for the hybrid KDA layers, and scheduler settings for long prefills) and will update this section.
<!-- /LONG CONTEXT -->

## 1. The model

- **Ling-3.2-flash**, inclusionAI, announced 2026-12-07, MIT license. Text, image and video in, text out. Reasoning (thinking on by default) and tool calling.
- **Size:** 560B total parameters, 25B active per token.
- **Layers:** 72: 63 KDA linear-attention layers and 9 gated MLA layers. Layers 0 to 3 are dense; layers 4 to 71 are MoE with 512 routed experts plus one shared expert. One MTP layer (layer 72) for speculative decoding. A vision encoder.
- **Context:** 262,144 tokens native, 1,048,576 with the official YaRN x4 setting.
- **Official weights:** FP8 only, 574.7 GB. Four Sparks have 4 x 128 GB, so it does not fit.
- **This build:** [Tech2wild/Ling-3.2-flash-NVFP4](https://huggingface.co/Tech2wild/Ling-3.2-flash-NVFP4), 331.4 GB in 54 shards. The routed experts are NVFP4 (4-bit weights, BF16 activations). Everything else is byte-for-byte the official FP8 release. Details in section 7.

**Why the KV pool is so large:** 63 of the 72 layers are KDA linear attention, which keeps a fixed-size state per request instead of a growing cache. Only the 9 MLA layers (and the MTP layer) store a KV cache that grows with context. That is why 1M-token requests fit at all on 4 x 128 GB.

## 2. Hardware and software (as tested)

| Item | Value |
|---|---|
| Boxes | 4x NVIDIA DGX Spark, GB10 (sm_121), 128 GB unified memory each (about 121.6 GiB visible to Linux) |
| Link | one ConnectX-7 port per node, all four on one subnet, RoCE v2, NCCL over IB verbs (`NCCL_NET=IB`) |
| Image | `vllm/vllm-openai:nightly-eff4de9be3c901c6ad12cb651de64e4b10ced219`, digest `sha256:7474ce29a0708258e5de643b44bac82755dadc4c3360ffff0ff6b2d0c53e19be` (multi-arch with arm64, 27.7 GB) |
| vLLM inside | `0.34.0rc1.dev1163+geff4de9be`, torch 2.14.0+cu130, Python 3.14 |
| Weights | `Tech2wild/Ling-3.2-flash-NVFP4` revision `cbea2ab5feb82efd3488f2e0b3045929c5ad2ab8`, built from `inclusionAI/Ling-3.2-flash` revision `2c2bc8b2842ac6668912601b190fd2e3416519e8` |
| Weights placement | one copy on rank 0's NVMe, NFS read-only to ranks 1 to 3 |
| Per node | 78.1 GiB of weights, `--gpu-memory-utilization 0.80` (about 97 GiB for the instance), the rest for the OS and NCCL |

## 3. Quick start

Everything below runs on **all four nodes** unless it says rank 0. Each node needs Docker with the NVIDIA runtime, `/dev/infiniband`, `patch`, and passwordless `sudo` for dropping the page cache (the launcher keeps going without it, but GB10 counts page cache against free GPU memory).

**1. Image, recipe and patched files (every node):**

```bash
docker pull vllm/vllm-openai:nightly-eff4de9be3c901c6ad12cb651de64e4b10ced219
git clone https://github.com/tonyd2wild/Ling-3.2-flash-NVFP4-4x-DGX-Spark.git
cd Ling-3.2-flash-NVFP4-4x-DGX-Spark
./patches/prepare.sh        # builds patches/patched/{fp8.py,triton_decode_attention.py,extensible_kv_cache.py}
```

`prepare.sh` copies the three stock files out of the image (`docker create` + `docker cp`, nothing runs), checks their sha256 against the image we tested, applies the diffs in `patches/`, and checks the result. It refuses to continue if the image's files differ.

**2. Weights (331.5 GB).** Either one copy on rank 0 shared over NFS (what we did), or a copy on every node.

```bash
# rank 0
pip install -U "huggingface_hub[cli]"
hf download Tech2wild/Ling-3.2-flash-NVFP4 \
  --revision cbea2ab5feb82efd3488f2e0b3045929c5ad2ab8 \
  --local-dir ~/models/Ling-3.2-flash-NVFP4
```

For NFS: export rank 0's models folder read-only to the link subnet (a line like `<models-dir> <subnet>(ro,no_subtree_check)` in `/etc/exports` with the absolute path, then `sudo exportfs -ra`), and on ranks 1 to 3:

```bash
sudo mkdir -p /mnt/models
sudo mount -t nfs -o ro,vers=3 <rank0-link-ip>:<models-dir> /mnt/models
test -f /mnt/models/Ling-3.2-flash-NVFP4/model-00054-of-00054.safetensors && echo NFS OK
```

**3. Cluster config (every node).** Either edit the config block at the top of `launch-tp4.sh` or export the same values everywhere:

```bash
export NODE_IPS="<ip0> <ip1> <ip2> <ip3>"                    # ConnectX-7 link IPs, rank 0 (head) first
export MODEL_DIR=~/models/Ling-3.2-flash-NVFP4               # rank 0; on NFS workers: /mnt/models/Ling-3.2-flash-NVFP4
# only if your names differ from the DGX Spark defaults:
# export IB_HCA=rocep1s0f0 NET_IF=enp1s0f0np0 FABRIC_CIDR=<link subnet>/24
```

**4. Launch, workers first, then the head.** Each command runs on its own node:

```bash
./launch-tp4-1m-fp8kv.sh 3      # rank 3
./launch-tp4-1m-fp8kv.sh 2      # rank 2
./launch-tp4-1m-fp8kv.sh 1      # rank 1
./launch-tp4-1m-fp8kv.sh 0      # rank 0, the head: serves http://<head>:8000/v1
```

That is the 1M context, FP8 KV, MTP 3 setup. For the fastest single stream (BF16 KV, 262K), use `./launch-tp4.sh <rank>` instead, on all four.

**5. Wait and check (rank 0):**

```bash
docker logs -f vllm_ling32flash           # first boot about 16 minutes; wait for "Application startup complete"
curl -s http://localhost:8000/v1/models   # lists ling-3.2-flash
./smoke_test.sh http://localhost:8000
python3 bench/bench.py http://localhost:8000 single
```

Look for the KV line in the head's log, for example on the 1M / FP8 KV setup:

```
GPU KV cache size: 1,775,386 tokens
```

**Stop:** `./stop.sh` on all four nodes. Always stop all four before a relaunch: a fresh rank that meets a dying one hangs at rendezvous. The containers use `--restart no`, so after a reboot or power cut relaunch them by hand in the same order.

### Launcher knobs

Set the same values on all four nodes.

| Variable | Default | What |
|---|---|---|
| `NODE_IPS` | (required) | the four link IPs, rank 0 first |
| `MODEL_DIR` | `~/models/Ling-3.2-flash-NVFP4` | weights path on this node |
| `KVDTYPE` | `auto` (BF16) | `fp8` for the FP8 KV cache; also mounts the GB10 kernel fix |
| `MAXLEN` | 262144 | `--max-model-len`; 1048576 needs `HF_OVERRIDES` |
| `HF_OVERRIDES` | empty | `--hf-overrides`; `"$(cat hf_1m.json)"` is the official 1M YaRN setting |
| `MTP` | 3 | draft tokens; 0 turns MTP off |
| `GMU` | 0.80 | `--gpu-memory-utilization` |
| `SEQS` | 8 | `--max-num-seqs` |
| `MAX_BATCHED` | 8192 | `--max-num-batched-tokens` (chunked prefill size) |
| `GROWTH_CAP_GIB` | 10 | torch allocator growth cap (section 5); empty = stock behavior |
| `DEEPGEMM` | 0 | keep 0 on GB10 (section 6) |
| `EP` | 0 | 1 = `--enable-expert-parallel` (fallback, see troubleshooting) |
| `EAGER` | 0 | 1 = `--enforce-eager`, for debugging |
| `PORT`, `MPORT` | 8000, 29551 | API port, rendezvous port |
| `IB_HCA`, `NET_IF`, `FABRIC_CIDR` | `rocep1s0f0`, `enp1s0f0np0`, head IP's /24 | NCCL device, socket interface, `NCCL_IB_ADDR_RANGE` |
| `MIN_AVAIL_GIB` | 105 | refuse to boot below this MemAvailable |
| `VLLM_EXTRA` | empty | extra `vllm serve` flags |

## 4. 1M context

`hf_1m.json` is the YaRN override from the official model card's vLLM recipe, unchanged: `max_position_embeddings` 1,048,576, `rope_type` yarn, `factor` 4.0, `original_max_position_embeddings` 262,144. `launch-tp4-1m-fp8kv.sh` sets three things and calls `launch-tp4.sh`:

```bash
KVDTYPE=fp8 MAXLEN=1048576 HF_OVERRIDES="$(cat hf_1m.json)" ./launch-tp4.sh <rank>
```

With FP8 KV the pool is 1,775,386 tokens, enough for 1.69 full 1M-token requests at once, or many shorter ones (up to `SEQS`). With BF16 KV the pool at the same memory setting is 774,996 tokens (MTP on), less than one full 1M-token request, which is why we pair 1M with FP8 KV.

## 5. FP8 KV cache on GB10: why it needs a fix

On this vLLM image, `--kv-cache-dtype fp8` crashes at engine start on GB10 with Triton `OutOfResources: out of resource: shared memory, Required: 102400, Hardware limit: 101376`. We hit and fixed this first on [Ling-3.2-air on one Spark](https://github.com/tonyd2wild/Ling-3.2-air-NVFP4-DGX-Spark). Ling-3.2-flash uses the same MLA decode path, so this recipe mounts the same fix whenever `KVDTYPE` starts with `fp8`. (We did not boot flash with FP8 KV without it.)

1. **`patches/triton_decode_attention.patch`: MLA decode kernel shared memory.** For an FP8 KV cache, the grouped MLA decode kernel launches with `num_stages=2`. The FP8 tile plus its BF16 dequant copies then need 102,400 B of shared memory per block, 1 KB more than GB10's opt-in limit of 101,376 B. The patch uses `num_stages=1` when the KV cache is FP8 and the GPU's opt-in shared memory is under 110 KB (GB10 sm_121, and by the same check sm_120, sm_89 and sm_86). The air repo has a kernel correctness test and timings for it.
2. **`patches/extensible_kv_cache.patch`: cap on torch allocator growth.** After warmup, stock vLLM lets the torch caching allocator grow into all memory left free after the KV cache. On unified memory a long prefill can then grow and fragment the allocator until the host runs out of memory. The patch reads `FP8FIX_TORCH_GROWTH_GIB` and caps the reservation at the post-warmup reservation plus that many GiB. The launcher sets it to 10 by default (BF16 and FP8 KV alike). Without the variable the file behaves like stock vLLM.

Look for this line in the head's log: `[fp8fix] capping torch reservation at ...`.

## 6. The vLLM patch for NVFP4 experts

The checkpoint keeps the release's FP8 `quantization_config`, so vLLM loads it through `Fp8Config`. We kept it that way on purpose: vLLM's Ling model code has block-FP8 handling that only runs under `Fp8Config` (a separate BF16 `b_proj`, shared-expert padding for TP because 1280 / 4 = 320 is not a multiple of 128, a replicated MLA `g_proj` under TP), and the non-expert layers stay byte-identical to the release.

Stock vLLM does not know the routed-expert format, so `config.json` sets `quantization_config.store_dtype: "nvfp4a16"`, and `patches/fp8_nvfp4a16.patch` (about 25 lines in `fp8.py`) maps it to vLLM's own NVFP4 MoE method (`CompressedTensorsW4A4Nvfp4MoEMethod` in A16 mode). A16 checkpoints carry no input scales, so the patch fills those unused parameters with 1.0. On GB10 the experts then run on the Marlin NVFP4 kernel (`MarlinExperts [w=nvfp4, a=none]`). The launcher checks that the mounted `fp8.py` carries the patch marker.

**GB10 kernel settings** (set by the launcher with `DEEPGEMM=0`):

- `VLLM_DISABLED_KERNELS=DeepGemmFp8BlockScaledMMKernel,CutlassFp8BlockScaledMMKernel,FlashInferFp8DeepGEMMDynamicBlockScaledKernel`
- `VLLM_MOE_USE_DEEP_GEMM=0` and `VLLM_DEEP_GEMM_WARMUP=skip`

Without them vLLM picks DeepGEMM for the FP8 linears, which compiles about 11,800 kernels at roughly 2 seconds each during startup (hours). With DeepGEMM off it picks a CUTLASS kernel that fails on the MLA `fused_qkv_a_proj` (output width 2112, `cutlass_gemm_caller ... Invalid status`). With the settings above the FP8 linears use the B12x block-FP8 kernel and that one layer uses Marlin FP8.

## 7. How the NVFP4 build was made, and how it was checked

**What is quantized.** All 512 routed experts in every MoE layer (layers 4 to 71) and in the MTP layer (72): 35,328 experts, 105,984 weight matrices. Each matrix is stored as E2M1 4-bit values (two per byte), one FP8 E4M3 scale per 16 input values, and one FP32 global scale per matrix (an expert's gate and up matrices share one, because vLLM fuses them). Activations stay BF16, so no calibration data is involved.

**How the scales were picked.** Each expert was first dequantized exactly to FP32 from the release FP8 (128x128 block scales). For every block of 16 values the converter tried 8 scale candidates (the plain absmax scale times 1.0 to 1.5) and kept the one with the lowest squared error. On a sample of layers this lowered the error by about 21% compared with plain absmax rounding (NMSE 0.00905 to 0.00713).

**Kept exactly as released:** attention (KDA and gated MLA), the 4 dense layers, the shared expert, the router, embeddings, lm_head, the vision encoder and projector, and the non-expert parts of the MTP layer.

**Config fixes** (in the published `config.json`): `text_config.num_nextn_predict_layers: 1` (the release does not set it, so MTP was off by default); `model.layers.72.eh_proj` and `model.layers.72.mlp.gate` added to `modules_to_not_convert` (BF16 in the release but not listed); `store_dtype: "nvfp4a16"`.

**Weight error,** measured during conversion on all 105,984 expert matrices against the exact FP32 dequant of the release FP8 ([`results/quant/agg_stats.json`](results/quant/agg_stats.json)): mean NMSE 0.00709 (about 21.5 dB SNR), per-layer means 0.00709 to 0.00710; gate 0.00712, up 0.00712, down 0.00704; no non-finite values in the source.

Spot check on the finished files, decoding the stored bytes with an independent decoder (layers 4, 37, 70 and the MTP layer 72; experts 0, 129, 300, 511; gate, up and down) ([`results/quant/nmse_spot.json`](results/quant/nmse_spot.json)):

| layer | matrices | mean NMSE | worst NMSE | min SNR (dB) | min cosine |
|---|---|---|---|---|---|
| 4 (first MoE layer) | 12 | 0.00711 | 0.00716 | 21.4 | 0.99641 |
| 37 (middle) | 12 | 0.00706 | 0.00711 | 21.5 | 0.99644 |
| 70 (late) | 12 | 0.00716 | 0.00735 | 21.3 | 0.99635 |
| 72 (MTP) | 12 | 0.00710 | 0.00717 | 21.4 | 0.99641 |

**Integrity checks on all 54 shards** ([`results/quant/integrity.jsonl`](results/quant/integrity.jsonl), [`results/quant/finalize.json`](results/quant/finalize.json)):

- the expected dtype and shape of every tensor, derived from the 54 release FP8 headers: 320,342 tensors expected, 320,342 present;
- every shard's header matches the index, every tensor has the expected dtype and shape, the byte ranges tile each file with no gaps or overlaps, and the shards hold nothing else;
- a NaN/Inf scan of every non-packed tensor (214,358 tensors, 53.6 GB; the packed 4-bit bytes have no NaN or Inf codes): none found;
- every expert global scale positive and finite, no zero block scales;
- a header-only index check on the final folder: 54 files, 320,342 tensors, 331,459,818,568 bytes, no problems.

**Loader tests before the full run** (one GB10, results in [`results/trunc/`](results/trunc/)): an 8-layer cut of the checkpoint (7 KDA, 1 MLA, 4 MoE layers, plus vision) loads with the patch and generates, in eager mode and with torch.compile + CUDA graphs. The same cut with every expert sliced to the TP4 per-GPU width (320 of 1280) also loads and generates. This build against the official FP8 on the same cut: top-1 next-token agreement 92.1% over 126 positions, mean absolute log-probability difference of the true token 0.044 ([`results/trunc/compare_fp8_vs_nvfp4_L8.json`](results/trunc/compare_fp8_vs_nvfp4_L8.json)). An 8-layer cut produces no meaningful text, so this compares the two quantizations, not answer quality. The real MTP layer also loads as vLLM's MTP draft with its NVFP4 experts, and speculative decoding with 3 draft tokens runs.

### Reproducing the quant

The scripts are in `quant/`. We converted on one DGX Spark while a second box held the 574.7 GB release and received the output, so the pipeline pulls one shard at a time over SSH, converts it on the GPU inside the vLLM image, and pushes it back. Total wall time was about 2 h 17 min, limited by the 1 GbE link between the two boxes; GPU convert time was 4,981 s for all 54 shards.

```bash
# 1. on the storage box: the official release
hf download inclusionAI/Ling-3.2-flash --revision 2c2bc8b2842ac6668912601b190fd2e3416519e8 \
  --local-dir /var/tmp/models/Ling-3.2-flash-FP8

# 2. on the GB10: convert all 54 shards (resumable; manifests land in $LING_WORK/work/man)
export STORE_HOST=<user>@<storage-box> LING_WORK=~/ling32flash
python3 quant/run_pipeline.py

# 3. config.json + index for the new checkpoint, then the whole-model error stats
#    ($LING_WORK/meta = the release's small files: config, index, tokenizer, remote code)
python3 quant/finalize.py $LING_WORK/meta $LING_WORK/work/man $LING_WORK/work/final
python3 quant/agg_stats.py $LING_WORK/work/man $LING_WORK/results/agg_stats.json
#    copy work/final/* next to the 54 shards on the storage box

# 4. integrity pass over all shards + NMSE spot check
bash quant/integrity.sh
```

If the release and the GPU are on the same box, you can skip the pipeline and run the converter directly inside the image, one shard at a time:
`python3 quant/convert_shard.py <fp8-shard> <out-shard> <manifest.json>`.

| File | What |
|---|---|
| `quant/convert_shard.py` | One FP8 shard in, one NVFP4-experts shard out, plus a manifest with per-layer error stats. |
| `quant/nvfp4lib.py` | FP8 block dequant, the NVFP4 quantizer with the 8-candidate scale search, and an independent decoder. |
| `quant/run_pipeline.py` | Pull, convert, push loop for a two-box setup (resumable). |
| `quant/finalize.py` | Builds `config.json` (MTP fixes, `store_dtype`) and the index, and checks tensor coverage against the release. |
| `quant/agg_stats.py` | Whole-model error stats from the manifests. |
| `quant/errstats.py` | Compares plain absmax rounding with the 4 and 8 candidate scale searches on one shard. |
| `quant/integrity.sh` | Runs the checks above (`build_expected.py`, `check_stream.py`, `stream_ranges.py`, `verify_index.py`, `nmse_spot.py`). |
| `quant/tests/` | The truncated-model loader tests: `make_truncated.py`, `slice_experts.py` (TP4 width), `extract_mtp.py` + `mtp_test.sh` (MTP layer), `test_trunc.py` + `run_trunc_test.sh`, `compare_trunc.py`. |

## 8. Using it

OpenAI-compatible at `http://<head>:8000/v1`, model name `ling-3.2-flash`.

Thinking is **on** by default. For fast, direct answers turn it off per request:

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "ling-3.2-flash",
  "messages": [{"role": "user", "content": "Explain KDA linear attention in two sentences."}],
  "max_tokens": 512,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

With thinking on, the reasoning arrives in `reasoning_content` and the answer in `content`. inclusionAI recommends `temperature 1.0`, `top_p 0.95`, `top_k 20`. Tool calls work through `--tool-call-parser ling3`; images through the usual `image_url` content parts.

## 9. Known limits

- **Patched vLLM.** The NVFP4 expert format needs the `fp8.py` patch; it is not in upstream vLLM. `prepare.sh` only accepts the pinned image. On another image, read the three small diffs and apply them by hand.
- **Quality.** Checked at the weight level (above), with the smoke tests and 5 short reasoning questions. No benchmark comparison against the official FP8 release yet.
- **Prefill speed.** About 450 to 475 tok/s today, so long prompts are slow to start and one long prompt holds up new requests. Prefix caching barely hits on this hybrid model in our setup, so a chat re-reads its whole history each turn. Details and status in the Long context section.
- **Long context.** The 1M setting is configured and accepted; only the lengths listed in the Long context section were tested end to end.
- **Speed.** Measured with up to 8 concurrent streams (`SEQS=8`). MTP acceptance is in the sweep tables (about 2.0 to 2.9). Video input was not tested.
- **Expert parallel** (`EP=1`) is a fallback we did not need; it was not tested on the full model.
- **Boot.** First boot is about 16 minutes. The compile cache in `/var/tmp/ling32flash-vllm-cache` makes later boots faster. The containers do not restart on their own after a reboot.
- **Unified memory.** On a DGX Spark the GPU and the OS share the same memory. Do not run other large jobs on these nodes while the server is up. An out-of-memory on GB10 can hang a node until a power cycle.

## 10. Troubleshooting

- **Anything fails:** `docker logs --tail 80 vllm_ling32flash` on the head and on each worker.
- **Hangs at rendezvous:** run `./stop.sh` on all four, check `NODE_IPS`, `IB_HCA`, `NET_IF` and `FABRIC_CIDR`, then relaunch workers first.
- **MoE kernel error about the 320-wide expert slice (1280 / 4):** relaunch all four with `EP=1` (each rank then holds 128 whole experts).
- **Boot stuck at "DeepGEMM warmup", or `cutlass_gemm_caller ... Invalid status`:** the FP8 kernel settings did not reach that container. Check `DEEPGEMM` is 0 or unset on every node.
- **`OutOfResources ... shared memory, Required: 102400, Hardware limit: 101376`:** FP8 KV without the kernel fix. Check `patches/patched/triton_decode_attention.py` exists on every node (`./patches/prepare.sh`).
- **Out of memory during load:** `GMU=0.76`, `MAXLEN=131072`, or `MTP=0`. If MemAvailable runs low on NFS workers while the weights load, drop the page cache in a loop during the boot (`while sleep 15; do sync; echo 1 | sudo tee /proc/sys/vm/drop_caches >/dev/null; done`).
- **Compile or CUDA graph failure:** `EAGER=1` to confirm the weights load, then report it.
- **`MemAvailable ... refusing to boot`:** something else is using memory on that node. Stop it, or lower `MIN_AVAIL_GIB` if you know what you are doing.

## 11. Files

| File | What |
|---|---|
| `launch-tp4.sh` | Starts one rank (`0` to `3`). Config block at the top. Defaults: BF16 KV, 262K, MTP 3. |
| `launch-tp4-1m-fp8kv.sh` | Same, with 1M context (YaRN), FP8 KV and MTP 3. What we serve. |
| `hf_1m.json` | The official 1M YaRN override. |
| `stop.sh` | Stops and removes the container on this node. |
| `smoke_test.sh` | Model list, chat, tool call, image, a speed read. |
| `patches/prepare.sh` | Builds `patches/patched/` from the pinned image and the three diffs, with sha256 checks. |
| `patches/*.patch` | The three vLLM diffs (sections 5 and 6). |
| `bench/bench.py` | Single-stream and N-stream decode speed (the Results table). |
| `bench/sweep.py` | Full sweep: 8 prompt types single stream, then 1, 2, 4, 6, 8 streams, with MTP acceptance. |
| `bench/quality.py` | 5 short reasoning questions with thinking on. |
| `bench/longctx.py` | Needle-in-a-haystack at a chosen prompt length and depth. |
| `quant/` | The FP8 to NVFP4 converter and the checks (section 7). |
| `results/` | Conversion stats, integrity scan and the truncated-model test outputs. |

The bench scripts use only the Python standard library and read `BASE_URL` (default `http://localhost:8000`).

## Credits

- [inclusionAI](https://huggingface.co/inclusionAI) for [Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash) (MIT). See the official card for benchmarks, architecture details and the SGLang and vLLM recipes, including the 1M YaRN setting used here.
- The [vLLM project](https://github.com/vllm-project/vllm) for Ling support, the NVFP4 MoE method and the Marlin kernels this recipe runs on.
- Sibling recipe: [Ling-3.2-air (NVFP4) on one DGX Spark](https://github.com/tonyd2wild/Ling-3.2-air-NVFP4-DGX-Spark), where the two GB10 patches come from.

Unofficial community recipe, not affiliated with inclusionAI or NVIDIA.

## License

The scripts and docs in this repo are MIT (see `LICENSE`). The three files in `patches/*.patch` are changes to vLLM source code, which is licensed under the Apache License 2.0; those diffs are offered under the same Apache License 2.0. `prepare.sh` builds the patched files from your own copy of the vLLM image, and this repo does not include vLLM source files. The model weights are not included; Ling-3.2-flash and the NVFP4 build are MIT under their own repos.
