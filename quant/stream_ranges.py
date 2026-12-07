#!/usr/bin/env python3
"""Storage-side helper (stdlib only, light): stream a safetensors header plus chosen tensors' raw bytes.

usage: python3 - FILE [MODE] < stream_ranges.py > stream
  MODE float  (default): every tensor whose dtype is not U8 (packed NVFP4 bytes cannot be NaN/Inf)
  MODE names:<a,b,...>  : only the named tensors
Frame: u64 header_len, header JSON, then per tensor: u32 name_len, name, u64 nbytes, raw bytes.
Read pages are dropped from the page cache right away (POSIX_FADV_DONTNEED) so the box's RAM is untouched.
"""
import json
import os
import struct
import sys

path = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "float"
out = sys.stdout.buffer
fd = os.open(path, os.O_RDONLY)
n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
hdr = os.pread(fd, n, 8)
out.write(struct.pack("<Q", n) + hdr)
h = json.loads(hdr)
base = 8 + n
if mode.startswith("names:"):
    want = set(mode[6:].split(","))
    sel = [k for k in h if k in want]
else:
    sel = [k for k in h if k != "__metadata__" and h[k]["dtype"] != "U8"]
sel.sort(key=lambda k: h[k]["data_offsets"][0])
CH = 16 << 20
for k in sel:
    a, b = h[k]["data_offsets"]
    kb = k.encode()
    out.write(struct.pack("<I", len(kb)) + kb + struct.pack("<Q", b - a))
    off = base + a
    end = base + b
    while off < end:
        m = min(CH, end - off)
        out.write(os.pread(fd, m, off))
        os.posix_fadvise(fd, off, m, os.POSIX_FADV_DONTNEED)
        off += m
out.flush()
os.close(fd)
