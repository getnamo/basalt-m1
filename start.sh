#!/bin/bash
# Start the Qwen4 chat stack: basalt REST server (:8080) + chat page proxy (:8090).
# Usage: ./start.sh   ·   stop with: ./stop.sh
set -u

DIR="$(cd "$(dirname "$0")" && pwd)"
PIDDIR="$DIR/.pids"
mkdir -p "$PIDDIR"

MODEL="goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX"
BIN="$DIR/.build/out/Products/Release/Basalt"
if [ ! -x "$BIN" ]; then
  products="$(cd "$DIR" && swift build -c release --show-bin-path)" || exit 1
  BIN="$products/Basalt"
fi
API_PORT=8080
PAGE_PORT=8090

running() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

if running "$PIDDIR/server.pid" || running "$PIDDIR/proxy.pid"; then
  echo "Already running (server: $(cat "$PIDDIR/server.pid" 2>/dev/null), proxy: $(cat "$PIDDIR/proxy.pid" 2>/dev/null))."
  echo "Chat page: http://127.0.0.1:$PAGE_PORT"
  exit 1
fi

if [ ! -x "$BIN" ] || [ ! -s "$(dirname "$BIN")/mlx.metallib" ]; then
  echo "Missing Basalt or mlx.metallib. Run ./build.sh in $DIR first." >&2
  exit 1
fi

python3 - "$API_PORT" "$PAGE_PORT" <<'PYTHON' || exit 1
import socket
import sys
for port in sys.argv[1:]:
    with socket.socket() as test:
        test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            test.bind(("127.0.0.1", int(port)))
        except OSError as error:
            sys.exit(f"Cannot start on port {port} ({error}). Stop any other running chat stack first.")
PYTHON

echo "Starting basalt server (model load takes a minute or two)…"
if [ "${QWEN4_M1_TUNING:-1}" = 1 ]; then
  export BASALT_QWEN4_STREAM_OVERLAP="${BASALT_QWEN4_STREAM_OVERLAP:-1}"
  export BASALT_QWEN4_ROUTE="${BASALT_QWEN4_ROUTE:-1}"
  export BASALT_QWEN4_METAL="${BASALT_QWEN4_METAL:-1}"
  export BASALT_QWEN4_SSD="${BASALT_QWEN4_SSD:-1}"
  export BASALT_QWEN4_DISPATCH="${BASALT_QWEN4_DISPATCH:-1}"
  export BASALT_QWEN4_RESIDENT="${BASALT_QWEN4_RESIDENT:-1}"
  export BASALT_QWEN4_FULL_LAYERS="${BASALT_QWEN4_FULL_LAYERS-auto}"
  export BASALT_QWEN4_DECODE_MASK="${BASALT_QWEN4_DECODE_MASK:-1}"
  export BASALT_QWEN4_ATTENTION="${BASALT_QWEN4_ATTENTION:-1}"
  export BASALT_QWEN4_SPARSE="${BASALT_QWEN4_SPARSE:-1}"
  export BASALT_QWEN4_WIDE="${BASALT_QWEN4_WIDE:-1}"
  export BASALT_QWEN4_INDEX="${BASALT_QWEN4_INDEX:-1}"
  export BASALT_QWEN4_PAIR_HEADS="${BASALT_QWEN4_PAIR_HEADS:-1}"
  export BASALT_QWEN4_WEIGHTED="${BASALT_QWEN4_WEIGHTED:-1}"
  if [ "$BASALT_QWEN4_SSD" = 1 ] && [ "${QWEN4_M1_VICTIM_CACHE:-0}" = 1 ]; then
    export BASALT_QWEN4_VICTIMS="${BASALT_QWEN4_VICTIMS:-45,15,16,0,7,6,0,0,2,0,0,0,3,12,31,0,0,0,20,0,0,0,1,10,0,1,11,0,0,4,0,0,0,0,0,5,6,6,9,30}"
  fi
  export MLX_MAX_OPS_PER_BUFFER="${MLX_MAX_OPS_PER_BUFFER:-12}"
  export MLX_MAX_MB_PER_BUFFER="${MLX_MAX_MB_PER_BUFFER:-16}"
fi
stream_args=(--expert-streaming --experimental-ple-on-disk)
if [ -n "${QWEN4_EXPERT_CACHE_GB:-}" ]; then
  stream_args+=(--expert-cache-gb "$QWEN4_EXPERT_CACHE_GB")
fi
nohup "$BIN" serve --model "$MODEL" --rest \
  "${stream_args[@]}" \
  > "$DIR/server.log" 2>&1 &
SERVER_PID=$!
disown "$SERVER_PID" 2>/dev/null
echo "$SERVER_PID" > "$PIDDIR/server.pid"

# Wait for the model to finish loading (up to 10 minutes).
READY=0
for _ in $(seq 1 600); do
  if grep -q "loaded and initialized" "$DIR/server.log" 2>/dev/null &&
     curl -fsS -o /dev/null -m 2 "http://127.0.0.1:$API_PORT/v1/models" 2>/dev/null; then
    READY=1
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Server died during startup — last lines of $DIR/server.log:" >&2
    tail -5 "$DIR/server.log" >&2
    rm -f "$PIDDIR/server.pid"
    exit 1
  fi
  sleep 1
done
if [ "$READY" -ne 1 ]; then
  echo "Model did not finish loading within 600 s — see $DIR/server.log" >&2
  kill "$SERVER_PID" 2>/dev/null
  rm -f "$PIDDIR/server.pid"
  exit 1
fi
echo "Model loaded."

echo "Starting chat proxy…"
nohup python3 "$DIR/proxy.py" "$PAGE_PORT" "$API_PORT" > "$DIR/proxy.log" 2>&1 &
PROXY_PID=$!
disown "$PROXY_PID" 2>/dev/null
echo "$PROXY_PID" > "$PIDDIR/proxy.pid"

# Verify the page actually answers before declaring success.
PAGE_OK=0
for _ in $(seq 1 10); do
  if curl -s -o /dev/null -m 2 "http://127.0.0.1:$PAGE_PORT/" && \
     [ "$(curl -s -o /dev/null -m 2 -w '%{http_code}' "http://127.0.0.1:$PAGE_PORT/")" = "200" ]; then
    PAGE_OK=1; break
  fi
  sleep 1
done
if [ "$PAGE_OK" -ne 1 ]; then
  echo "Proxy did not come up on port $PAGE_PORT — see $DIR/proxy.log" >&2
  tail -5 "$DIR/proxy.log" >&2
  exit 1
fi

echo
echo "  Chat page:  http://127.0.0.1:$PAGE_PORT"
echo "  API:        http://127.0.0.1:$API_PORT/v1/chat/completions"
echo "  Logs:       $DIR/server.log · $DIR/proxy.log"
echo "  Stop with:  $DIR/stop.sh"
