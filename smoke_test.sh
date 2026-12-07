#!/usr/bin/env bash
# smoke_test.sh [BASE_URL]  - after launch-tp4.sh is up: models, chat, tool call, image, speed, MTP line.
# Default BASE_URL = http://localhost:8000 (run it on the head, or pass http://<head-ip>:8000).
# Read-only against the server; prints a short PASS/FAIL list.
set -uo pipefail
B="${1:-${BASE_URL:-http://localhost:8000}}"
M=ling-3.2-flash
pass(){ echo "PASS $1"; }; fail(){ echo "FAIL $1: $2"; }
content(){ python3 -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; print(m.get("content") or "")' 2>/dev/null; }

curl -s -m 10 "$B/v1/models" | grep -q "\"$M\"" && pass models || fail models "no $M in /v1/models"

r=$(curl -s -m 120 "$B/v1/chat/completions" -H 'Content-Type: application/json' -d "{\"model\":\"$M\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Answer with the number only.\"}],\"max_tokens\":512,\"temperature\":0}")
echo "$r" | content | grep -q '391' && pass "chat (17*23=391)" || fail chat "$(echo "$r" | head -c 300)"

r=$(curl -s -m 120 "$B/v1/chat/completions" -H 'Content-Type: application/json' -d "{\"model\":\"$M\",\"messages\":[{\"role\":\"user\",\"content\":\"What's the weather in Atlanta right now?\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Current weather for a city\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],\"tool_choice\":\"auto\",\"max_tokens\":512,\"temperature\":0}")
echo "$r" | grep -q '"get_weather"' && pass "tool call" || fail "tool call" "$(echo "$r" | head -c 300)"

# 64x64 solid red PNG built with the stdlib (no download, no files)
IMG="data:image/png;base64,$(python3 -c '
import base64,struct,zlib
w=h=64
raw=b"".join(b"\x00"+b"\xff\x00\x00"*w for _ in range(h))
def ch(t,d): return struct.pack(">I",len(d))+t+d+struct.pack(">I",zlib.crc32(t+d)&0xffffffff)
png=b"\x89PNG\r\n\x1a\n"+ch(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))+ch(b"IDAT",zlib.compress(raw))+ch(b"IEND",b"")
print(base64.b64encode(png).decode())')"
r=$(curl -s -m 120 "$B/v1/chat/completions" -H 'Content-Type: application/json' -d "{\"model\":\"$M\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"$IMG\"}},{\"type\":\"text\",\"text\":\"What color is this image? One word.\"}]}],\"max_tokens\":256,\"temperature\":0}")
echo "$r" | content | grep -qi 'red' && pass "image (red)" || fail image "$(echo "$r" | head -c 300)"

# decode speed, 1 stream, ~400 tokens
t0=$(date +%s.%N)
r=$(curl -s -m 300 "$B/v1/chat/completions" -H 'Content-Type: application/json' -d "{\"model\":\"$M\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a 300-word story about a robot that learns to paint.\"}],\"max_tokens\":400,\"temperature\":0}")
t1=$(date +%s.%N)
n=$(echo "$r" | python3 -c 'import json,sys; print(json.load(sys.stdin)["usage"]["completion_tokens"])' 2>/dev/null || echo 0)
python3 -c "print(f'INFO speed ~{$n/($t1-$t0):.1f} tok/s end-to-end ($n tokens)')"
echo "INFO MTP: on the head run  docker logs vllm_ling32flash 2>&1 | grep -i 'acceptance' | tail -3"
