#!/bin/sh
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Launch the pure seeded-Omega Zero-CUDA Qwen 3.8 27B OpenAI-compatible HTTP server.
# Reference default: Exact FP8 (--fp8) + 128K context window.
# Opt-in speed modes: --w4 (Full-W4), --nvfp4 (Native SM121 OMMA), --mtp / --mtp4 / --mtp8 (auto-selects W4).
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
BIN="${Q38_SERVE_BIN:-$ROOT/build/q38/q38-serve}"
MODEL_DIR="${Q38_MODEL_DIR:-$HOME/models/qwen3.8-27b-fp8}"
PORT="${Q38_PORT:-18099}"
PRECISION_FLAG="--fp8"
EXTRA_FLAGS=""
SELF_TEST=0

usage() {
  cat << 'EOF'
usage: sh scripts/serve.sh [options]

Reference default: Exact FP8 (--fp8) + 128K context window.

Options:
  --model-dir PATH   Path to Qwen 3.8 27B FP8 model directory (default: $HOME/models/qwen3.8-27b-fp8)
  --port PORT        HTTP listen port (default: 18099)
  --fp8              Exact FP8 reference mode (default)
  --w4               Full-W4 block-32 mode
  --nvfp4            Native SM121 NVFP4 Tensor Core mode
  --mtp              Native 27B MTP speculative decode M=5 (selects W4 base if currently fp8)
  --mtp4             Native 27B MTP speculative decode M=4 (selects W4 base if currently fp8)
  --mtp8             Native 27B MTP speculative decode M=8 (selects W4 base if currently fp8)
  --self-test        Run built-in 128K self-test and exit
  -h, --help         Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --model-dir) MODEL_DIR="${2:-}"; shift 2 ;;
    --port) PORT="${2:-}"; shift 2 ;;
    --fp8) PRECISION_FLAG="--fp8"; shift ;;
    --w4) PRECISION_FLAG=""; shift ;;
    --nvfp4) PRECISION_FLAG="--nvfp4"; shift ;;
    --mtp|--mtp4|--mtp8)
      if [ "$PRECISION_FLAG" = "--fp8" ]; then
        PRECISION_FLAG=""
      fi
      EXTRA_FLAGS="$EXTRA_FLAGS $1"
      shift
      ;;
    --self-test) SELF_TEST=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ ! -x "$BIN" ]; then
  echo "error: $BIN not found; run 'sh scripts/build.sh' first" >&2
  exit 1
fi

if [ ! -d "$MODEL_DIR" ]; then
  echo "error: model directory not found: $MODEL_DIR" >&2
  echo "hint: pass --model-dir /path/to/qwen3.8-27b-fp8 or set Q38_MODEL_DIR" >&2
  exit 2
fi

if [ "$SELF_TEST" -eq 1 ]; then
  # shellcheck disable=SC2086
  exec "$BIN" --model-dir "$MODEL_DIR" $PRECISION_FLAG $EXTRA_FLAGS --self-test
fi

# shellcheck disable=SC2086
exec "$BIN" --model-dir "$MODEL_DIR" --port "$PORT" $PRECISION_FLAG $EXTRA_FLAGS
