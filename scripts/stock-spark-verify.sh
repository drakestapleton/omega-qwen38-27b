#!/bin/sh
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# External Stock DGX Spark Verification & Receipt Generator for omega-qwen38-27b.
# Defaults to Exact FP8 reference mode (--mode fp8); also supports w4 and w4-mtp.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
MODEL_DIR="${Q38_MODEL_DIR:-}"
BIN_DIR="${Q38_BIN_DIR:-$ROOT/build/q38}"
PORT="${Q38_PORT:-18193}"
MODE="${Q38_MODE:-fp8}"
OUT_DIR="${Q38_RECEIPT_DIR:-$ROOT/stock-spark-receipt}"
PINNED_Q38_SERVE_SHA256="90d4b40d689135663c55a3f50ed478fc98c7ee4bb410731dbcc888838196f353"

usage() {
  cat << 'EOF'
usage: sh scripts/stock-spark-verify.sh --model-dir PATH [options]

Options:
  --model-dir PATH       Path to Qwen 3.8 27B FP8 model directory (required)
  --bin-dir PATH         Directory containing q38-serve (default: ./build/q38)
  --port PORT            Local HTTP port for test server (default: 18193)
  --mode fp8|w4|w4-mtp   Precision mode: fp8 (default reference), w4, or w4-mtp
  --out-dir PATH         Output directory for sanitized receipt (default: ./stock-spark-receipt)
  -h, --help             Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --model-dir) MODEL_DIR="${2:-}"; shift 2 ;;
    --bin-dir) BIN_DIR="${2:-}"; shift 2 ;;
    --port) PORT="${2:-}"; shift 2 ;;
    --mode) MODE="${2:-}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -z "$MODEL_DIR" ]; then
  echo "error: --model-dir is required" >&2
  usage >&2
  exit 2
fi
if [ ! -d "$MODEL_DIR" ]; then
  echo "error: model directory not found: $MODEL_DIR" >&2
  exit 2
fi

EXTRA_FLAGS=""
case "$MODE" in
  fp8) EXTRA_FLAGS="--fp8" ;;
  w4) EXTRA_FLAGS="" ;;
  w4-mtp) EXTRA_FLAGS="--mtp" ;;
  *) echo "error: --mode must be fp8, w4, or w4-mtp (got: $MODE)" >&2; exit 2 ;;
esac

SERVE_BIN="$BIN_DIR/q38-serve"
if [ ! -x "$SERVE_BIN" ]; then
  echo "error: executable $SERVE_BIN not found" >&2
  exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "error: curl is required" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
RAW_LOG="$OUT_DIR/raw.log"
RECEIPT_MD="$OUT_DIR/receipt.md"
RECEIPT_JSON="$OUT_DIR/receipt.json"
: > "$RAW_LOG"

sanitize_stream() {
  sed \
    -e "s|$HOME|<HOME>|g" \
    -e "s|$MODEL_DIR|<MODEL_DIR>|g" \
    -e "s|$(id -un)|<USER>|g" \
    -e "s|$(hostname)|<HOST>|g"
}

log() {
  printf '%s\n' "$1" | sanitize_stream | tee -a "$RAW_LOG"
}

ARCH=$(uname -m)
KERNEL_REL=$(uname -r)
TS_UTC=$(date -u +%FT%TZ)
if command -v sha256sum >/dev/null 2>&1; then
  SERVE_SHA=$(sha256sum "$SERVE_BIN" | awk '{print $1}')
else
  SERVE_SHA=$(shasum -a 256 "$SERVE_BIN" | awk '{print $1}')
fi
SERVE_BYTES=$(wc -c < "$SERVE_BIN" | tr -d ' ')

LDD_OUT=$(ldd "$SERVE_BIN" 2>&1 || true)
case "$LDD_OUT" in
  *"not a dynamic executable"*|*"statically linked"*) STATIC_ELF="true" ;;
  *) STATIC_ELF="false" ;;
esac

SHA_STATUS="UNPINNED_DRIFT"
if [ "$SERVE_SHA" = "$PINNED_Q38_SERVE_SHA256" ]; then
  SHA_STATUS="MATCH_37E6D724"
fi

GPU_INFO=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || echo "unavailable")
LSMOD_NVIDIA=$(lsmod 2>/dev/null | awk '/^nvidia/ {printf "%s ", $1}' || true)
[ -n "$LSMOD_NVIDIA" ] || LSMOD_NVIDIA="unknown"

count_xids() {
  if dmesg 2>/dev/null | grep -i -c "NVRM: Xid" >/dev/null 2>&1; then
    dmesg 2>/dev/null | grep -i -c "NVRM: Xid" || true
  else
    echo "DMESG_RESTRICTED"
  fi
}

XID_BEFORE=$(count_xids)

log "=== External Stock-Spark Verification (omega-qwen38-27b) ==="
log "timestamp_utc: $TS_UTC"
log "arch: $ARCH"
log "kernel: $KERNEL_REL"
log "gpu_driver: $GPU_INFO"
log "nvidia_kmods: $LSMOD_NVIDIA"
log "mode: $MODE"
log "q38_serve_bytes: $SERVE_BYTES"
log "q38_serve_sha256: $SERVE_SHA ($SHA_STATUS)"
log "static_elf: $STATIC_ELF"
log "xid_before: $XID_BEFORE"

SRV_LOG="$OUT_DIR/server.log"
: > "$SRV_LOG"
SRV_PID=""
cleanup() {
  if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill "$SRV_PID" 2>/dev/null || true
    sleep 1
    kill -9 "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

START_NS=$(date +%s%N 2>/dev/null || date +%s000000000)
# shellcheck disable=SC2086
"$SERVE_BIN" --model-dir "$MODEL_DIR" --port "$PORT" $EXTRA_FLAGS > "$SRV_LOG" 2>&1 &
SRV_PID=$!

READY=0
ELAPSED_S=0
while [ "$ELAPSED_S" -lt 180 ]; do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    break
  fi
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
  ELAPSED_S=$((ELAPSED_S + 1))
done
READY_NS=$(date +%s%N 2>/dev/null || date +%s000000000)
LOAD_MS=$(( (READY_NS - START_NS) / 1000000 ))

HEALTH_JSON=""
MODELS_JSON=""
FACTUAL_JSON=""
HEALTH_CODE="000"
MODELS_CODE="000"
FACTUAL_CODE="000"

if [ "$READY" -eq 1 ]; then
  HEALTH_CODE=$(curl -s -o "$OUT_DIR/.health.tmp" -w "%{http_code}" "http://127.0.0.1:$PORT/health" || echo "000")
  HEALTH_JSON=$(cat "$OUT_DIR/.health.tmp" 2>/dev/null || true)
  MODELS_CODE=$(curl -s -o "$OUT_DIR/.models.tmp" -w "%{http_code}" "http://127.0.0.1:$PORT/v1/models" || echo "000")
  MODELS_JSON=$(cat "$OUT_DIR/.models.tmp" 2>/dev/null || true)
  FACTUAL_CODE=$(curl -s -o "$OUT_DIR/.factual.tmp" -w "%{http_code}" -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen3.8-27b-fp8","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":32,"temperature":0}' || echo "000")
  FACTUAL_JSON=$(cat "$OUT_DIR/.factual.tmp" 2>/dev/null || true)
  rm -f "$OUT_DIR/.health.tmp" "$OUT_DIR/.models.tmp" "$OUT_DIR/.factual.tmp"
fi

cleanup
SRV_PID=""
XID_AFTER=$(count_xids)
if [ "$XID_BEFORE" = "DMESG_RESTRICTED" ] || [ "$XID_AFTER" = "DMESG_RESTRICTED" ]; then
  XID_DELTA="DMESG_RESTRICTED"
else
  XID_DELTA=$((XID_AFTER - XID_BEFORE))
fi

sanitize_stream < "$SRV_LOG" > "$OUT_DIR/.srv.sanitized"
mv "$OUT_DIR/.srv.sanitized" "$SRV_LOG"

{
  echo "load_ms: $LOAD_MS"
  echo "health_http: $HEALTH_CODE $HEALTH_JSON"
  echo "models_http: $MODELS_CODE $MODELS_JSON"
  echo "factual_http: $FACTUAL_CODE $FACTUAL_JSON"
  echo "xid_after: $XID_AFTER"
  echo "xid_delta: $XID_DELTA"
} | sanitize_stream >> "$RAW_LOG"

VERDICT="FAIL"
if [ "$READY" -eq 1 ] && [ "$HEALTH_CODE" = "200" ] && [ "$MODELS_CODE" = "200" ] && [ "$FACTUAL_CODE" = "200" ]; then
  if [ "$ARCH" = "aarch64" ] && [ "$STATIC_ELF" = "true" ]; then
    VERDICT="PASS"
  else
    VERDICT="PARTIAL"
  fi
elif [ "$READY" -eq 1 ] && [ "$HEALTH_CODE" = "200" ]; then
  VERDICT="PARTIAL"
fi

if [ "$XID_DELTA" != "0" ] && [ "$XID_DELTA" != "DMESG_RESTRICTED" ] && [ "$VERDICT" = "PASS" ]; then
  VERDICT="PARTIAL"
fi

SUMMARY_JSON=$(python3 - "$FACTUAL_JSON" "$HEALTH_JSON" << 'PYEOF' 2>/dev/null || true
import json, sys
def safe_load(s):
    try:
        return json.loads(s)
    except Exception:
        return {}
fac = safe_load(sys.argv[1])
hlt = safe_load(sys.argv[2])
u = fac.get("usage", {})
t = fac.get("timings", {})
c = (fac.get("choices") or [{}])[0].get("message", {}).get("content", "")
ct = u.get("completion_tokens", 0) or 0
dm = t.get("decode_ms", 0) or 0
tps = round(ct * 1000.0 / dm, 2) if dm > 0 else 0.0
print(json.dumps({"health": hlt, "factual": {"prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": ct, "prefill_ms": t.get("prefill_ms", 0), "decode_ms": dm, "decode_tok_s": tps, "preview": c[:120]}}))
PYEOF
)
[ -n "$SUMMARY_JSON" ] || SUMMARY_JSON='{"note":"python3 json summary unavailable; inspect raw.log"}'

cat > "$RECEIPT_JSON" << EOF
{
  "receipt_type": "external-stock-spark",
  "repo": "omega-qwen38-27b",
  "omega_mv_commit": "37e6d7247c82c18ee44fee041ca3c63e7397f6f5",
  "timestamp_utc": "$TS_UTC",
  "verdict": "$VERDICT",
  "arch": "$ARCH",
  "kernel": "$KERNEL_REL",
  "gpu_driver": "$GPU_INFO",
  "nvidia_kmods": "$LSMOD_NVIDIA",
  "mode": "$MODE",
  "q38_serve_bytes": $SERVE_BYTES,
  "q38_serve_sha256": "$SERVE_SHA",
  "q38_serve_pin_status": "$SHA_STATUS",
  "static_elf": $STATIC_ELF,
  "load_ms": $LOAD_MS,
  "http_codes": {
    "health": "$HEALTH_CODE",
    "models": "$MODELS_CODE",
    "factual": "$FACTUAL_CODE"
  },
  "xid_delta": "$XID_DELTA",
  "inference_summary": $SUMMARY_JSON
}
EOF

cat > "$RECEIPT_MD" << EOF
# External Stock-Spark Receipt — omega-qwen38-27b

- **Timestamp (UTC):** \`$TS_UTC\`
- **Overall Verdict:** \`$VERDICT\` (raw external stock-Spark submission; published verbatim)
- **Architecture / Kernel:** \`$ARCH\` / \`$KERNEL_REL\`
- **GPU & Driver:** \`$GPU_INFO\` (kernel modules: \`$LSMOD_NVIDIA\`)
- **Mode:** \`$MODE\`
- **Binary:** \`q38-serve\` (\`$SERVE_BYTES\` bytes, static ELF: \`$STATIC_ELF\`, SHA-256: \`$SERVE_SHA\`, pin check: \`$SHA_STATUS\`)
- **Startup Load to \`/health\` 200:** \`${LOAD_MS} ms\`
- **HTTP Status Codes:** \`/health=$HEALTH_CODE\`, \`/v1/models=$MODELS_CODE\`, \`factual=$FACTUAL_CODE\`
- **NVRM Xid Delta:** \`$XID_DELTA\`
- **Summary JSON:** \`$SUMMARY_JSON\`
EOF

(
  cd "$OUT_DIR"
  if command -v sha256sum >/dev/null 2>&1; then
    LC_ALL=C sha256sum receipt.md receipt.json raw.log server.log > SHA256SUMS.txt
  else
    LC_ALL=C shasum -a 256 receipt.md receipt.json raw.log server.log > SHA256SUMS.txt
  fi
)

echo "Wrote sanitized Stock-Spark receipt ($VERDICT) to $OUT_DIR"
cat "$RECEIPT_MD"
