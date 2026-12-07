#!/usr/bin/env python3
"""Conversion pipeline: pull an FP8 shard from the storage host -> convert on this GB10 -> push the NVFP4 shard back.

Resumable: state/<shard>.done marks a shard that is on the storage host and size-checked.
The storage host only serves files (rsync over SSH; no compute there). For speed, open one persistent
SSH master first:  ssh -fNM -o ControlPath=$LING_WORK/ctl/store $STORE_HOST
Without it every rsync/ssh call opens its own connection, which also works.

env: STORE_HOST (user@host, required), SRC_DIR (release FP8 folder on the storage host), DST_DIR (NVFP4
     output folder on the storage host), LING_WORK (local work folder, default ~/ling32flash),
     KEEP_TEST_SHARDS (1 = keep the few local shards the truncated tests in tests/ need; 0 = delete all)
Converter: convert_shard.py runs inside the vLLM image (torch + CUDA on GB10), one shard at a time.
"""
import os
import queue
import subprocess
import sys
import threading
import time

HOME = os.path.expanduser("~")
BASE = os.environ.get("LING_WORK", f"{HOME}/ling32flash")
SCRIPTS = os.path.dirname(os.path.abspath(__file__))
W = f"{BASE}/work"
IN, OUT, MAN, STATE = f"{W}/in", f"{W}/out", f"{W}/man", f"{W}/state"
LOG = f"{BASE}/logs/pipeline.log"
CTL = f"{BASE}/ctl/store"
STORE = os.environ["STORE_HOST"]  # user@host of the box that holds the FP8 release and receives the output
SRC = os.environ.get("SRC_DIR", "/var/tmp/models/Ling-3.2-flash-FP8")
DST = os.environ.get("DST_DIR", "/var/tmp/models/Ling-3.2-flash-NVFP4")
IMAGE = "vllm/vllm-openai:nightly-eff4de9be3c901c6ad12cb651de64e4b10ced219"
N = 54
KEEP = os.environ.get("KEEP_TEST_SHARDS", "1") == "1"
KEEP_IN = {1, 2, 3, 4, 5} if KEEP else set()            # FP8 copies kept for the truncated FP8 reference model
KEEP_OUT = {1, 2, 3, 4, 5, 53, 54} if KEEP else set()   # NVFP4 copies kept for the truncated NVFP4 (+MTP) test
MAX_IN_PENDING = 3
MAX_OUT_PENDING = 10
N_PULL = 2
SSH = ["ssh", "-o", f"ControlPath={CTL}", "-o", "BatchMode=yes"]
RSH = f"ssh -o ControlPath={CTL} -o BatchMode=yes"

for d in (IN, OUT, MAN, STATE, os.path.dirname(LOG)):
    os.makedirs(d, exist_ok=True)
lock = threading.Lock()


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    with lock:
        with open(LOG, "a") as fh:
            fh.write(line + "\n")
        print(line, flush=True)


def name(i):
    return f"model-{i:05d}-of-{N:05d}.safetensors"


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def remote_ready():
    r = sh(SSH + [STORE, f"cd {SRC} && ls -1 model-*-of-{N:05d}.safetensors 2>/dev/null"])
    if r.returncode != 0:
        raise RuntimeError("ssh to the storage host failed: " + r.stderr.strip()[-300:])
    return {int(x[6:11]) for x in r.stdout.split()}


def done(i):
    return os.path.exists(f"{STATE}/{i}.done")


conv_q: "queue.Queue[int]" = queue.Queue()
push_q: "queue.Queue[int]" = queue.Queue()
failed = []
pulled = set()


def pending_out():
    return len([f for f in os.listdir(OUT) if f.endswith(".safetensors") and int(f[6:11]) not in KEEP_OUT])


def pending_in():
    return len([f for f in os.listdir(IN) if f.endswith(".safetensors") and int(f[6:11]) not in KEEP_IN])


inflight = set()
todo_lock = threading.Lock()
TODO = []


def init_todo():
    TODO.extend(i for i in range(1, N + 1) if not done(i))
    for i in list(TODO):  # already converted locally -> straight to push
        if os.path.exists(f"{OUT}/{name(i)}") and os.path.exists(f"{MAN}/{name(i)[:-12]}.json"):
            push_q.put(i)
            TODO.remove(i)
            pulled.add(i)


def puller(tid):
    while True:
        with todo_lock:
            if not TODO:
                return
            busy = pending_in() + len(inflight) >= MAX_IN_PENDING or pending_out() >= MAX_OUT_PENDING
        if busy:
            time.sleep(10)
            continue
        try:
            ready = remote_ready()
        except Exception as e:  # noqa: BLE001
            log(f"puller{tid}: {e}; retry in 60 s")
            time.sleep(60)
            continue
        with todo_lock:
            cand = [i for i in TODO if i in ready and i not in inflight]
            if not cand:
                i = None
            else:
                i = cand[0]
                inflight.add(i)
        if i is None:
            time.sleep(30)
            continue
        t0 = time.time()
        r = sh(["rsync", "-a", "-W", "--partial-dir=.rsync-partial", "-e", RSH, f"{STORE}:{SRC}/{name(i)}", f"{IN}/"])
        if r.returncode != 0:
            log(f"pull {i} FAILED rc={r.returncode}: {r.stderr.strip()[-300:]}; retry in 60 s")
            with todo_lock:
                inflight.discard(i)
            time.sleep(60)
            continue
        sz = os.path.getsize(f"{IN}/{name(i)}")
        log(f"pull {i} ok (t{tid}) {sz/1e9:.2f} GB in {time.time()-t0:.0f} s ({sz/1e6/max(1e-3, time.time()-t0):.0f} MB/s)")
        with todo_lock:
            TODO.remove(i)
            inflight.discard(i)
            pulled.add(i)
        conv_q.put(i)


def pullers():
    init_todo()
    ts = [threading.Thread(target=puller, args=(t,), daemon=True) for t in range(N_PULL)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    conv_q.put(-1)


def converter():
    uid, gid = os.getuid(), os.getgid()
    while True:
        i = conv_q.get()
        if i < 0:
            push_q.put(-1)
            return
        t0 = time.time()
        os.makedirs(f"{W}/home", exist_ok=True)
        cmd = ["docker", "run", "--rm", "--gpus", "all", "--name", f"ling32flash-conv-{i}",
               "--user", f"{uid}:{gid}", "-e", "HOME=/w/work/home", "--entrypoint", "python3",
               "-v", f"{BASE}:/w", "-v", f"{SCRIPTS}:/w/scripts:ro", "-w", "/w", IMAGE, "-I", "/w/scripts/convert_shard.py",
               f"/w/work/in/{name(i)}", f"/w/work/out/{name(i)}", f"/w/work/man/{name(i)[:-12]}.json"]
        r = sh(cmd)
        if r.returncode != 0:
            log(f"convert {i} FAILED rc={r.returncode}: {(r.stdout + r.stderr).strip()[-1500:]}")
            failed.append(i)
            continue
        last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        log(f"convert {i} ok in {time.time()-t0:.0f} s :: {last[:600]}")
        if i not in KEEP_IN:
            os.remove(f"{IN}/{name(i)}")
        push_q.put(i)


def pusher():
    r = sh(SSH + [STORE, f"mkdir -p {DST}"])
    if r.returncode != 0:
        log("pusher: mkdir on the storage host failed " + r.stderr)
    while True:
        i = push_q.get()
        if i < 0:
            return
        for attempt in range(5):
            t0 = time.time()
            r = sh(["rsync", "-a", "-W", "--chmod=F644", "--partial-dir=.rsync-partial", "-e", RSH, f"{OUT}/{name(i)}", f"{STORE}:{DST}/"])
            if r.returncode == 0:
                break
            log(f"push {i} attempt {attempt} FAILED: {r.stderr.strip()[-300:]}")
            time.sleep(60)
        else:
            failed.append(i)
            continue
        lsz = os.path.getsize(f"{OUT}/{name(i)}")
        rr = sh(SSH + [STORE, f"stat -c %s {DST}/{name(i)}"])
        rsz = int(rr.stdout.strip() or -1)
        if rsz != lsz:
            log(f"push {i} SIZE MISMATCH local {lsz} remote {rsz}")
            failed.append(i)
            continue
        open(f"{STATE}/{i}.done", "w").write(f"{lsz}\n")
        log(f"push {i} ok {lsz/1e9:.2f} GB in {time.time()-t0:.0f} s; done {len(os.listdir(STATE))}/{N}")
        if i not in KEEP_OUT:
            os.remove(f"{OUT}/{name(i)}")


if __name__ == "__main__":
    log(f"pipeline start pid={os.getpid()} todo={[i for i in range(1, N+1) if not done(i)]}")
    ts = [threading.Thread(target=t, daemon=True) for t in (pullers, converter, pusher)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log(f"pipeline end; done {len(os.listdir(STATE))}/{N}; failed={failed}")
    sys.exit(1 if failed else 0)
