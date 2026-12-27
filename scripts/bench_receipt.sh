#!/usr/bin/env bash
# Build a release binary and emit the honest 3-number benchmark receipt.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUNS="${BLOODRUST_BENCH_RUNS:-5}"
WARMUP="${BLOODRUST_BENCH_WARMUP:-1}"
OUT_DIR="${BLOODRUST_BENCH_OUT:-$ROOT/target/bench-receipt}"
mkdir -p "$OUT_DIR"

echo "building release binary..."
cargo build --release --locked -p bloodrust-llama

BIN="$ROOT/target/release/bloodrust-llama"

echo "binary honesty check..."
cargo run --quiet -p bloodrust-llama -- bench --verify-honesty --binary "$BIN"

PEAK_KB=""
if command -v /usr/bin/time >/dev/null 2>&1; then
  if /usr/bin/time -v true 2>&1 | grep -q 'Maximum resident set size'; then
    TIME_FMT="-v"
  elif /usr/bin/time -l true 2>&1 | grep -qi 'maximum resident set size'; then
    TIME_FMT="-l"
  else
    TIME_FMT=""
  fi
  if [[ -n "$TIME_FMT" ]]; then
    echo "measuring peak RSS via /usr/bin/time $TIME_FMT..."
    TIME_LOG="$OUT_DIR/time.log"
    /usr/bin/time "$TIME_FMT" "$BIN" bench --parity-only >/dev/null 2>"$TIME_LOG" || true
    if [[ "$TIME_FMT" == "-v" ]]; then
      PEAK_KB="$(grep -F 'Maximum resident set size (kbytes):' "$TIME_LOG" | awk '{print $NF}' || true)"
    else
      PEAK_BYTES="$(grep -i 'maximum resident set size' "$TIME_LOG" | awk '{print $1}' || true)"
      if [[ -n "${PEAK_BYTES:-}" ]]; then
        PEAK_KB=$((PEAK_BYTES / 1024))
      fi
    fi
  fi
fi

JSON_PATH="$OUT_DIR/receipt.json"
MD_PATH="$OUT_DIR/receipt.md"

"$BIN" bench --binary "$BIN" --runs "$RUNS" --warmup "$WARMUP" --json >"$JSON_PATH"
"$BIN" bench --binary "$BIN" --runs "$RUNS" --warmup "$WARMUP" --markdown >"$MD_PATH"

if [[ -n "${PEAK_KB:-}" ]]; then
  echo "external peak RSS sample (time): ${PEAK_KB} KiB" | tee -a "$OUT_DIR/notes.txt"
fi

echo "validating receipt JSON..."
python3 -m json.tool "$JSON_PATH" >/dev/null

echo "receipt JSON: $JSON_PATH"
echo "receipt Markdown: $MD_PATH"
cat "$MD_PATH"