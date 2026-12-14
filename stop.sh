#!/bin/bash
# Stop the Qwen4 chat stack (proxy + basalt server).
set -u

DIR="$(cd "$(dirname "$0")" && pwd)"
PIDDIR="$DIR/.pids"

stop_one() {
  local name="$1" pidfile="$PIDDIR/$1.pid"
  if [ -f "$pidfile" ]; then
    local pid
    pid=$(cat "$pidfile")
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null
      # Wait up to 10 s for a graceful exit, then force.
      for _ in $(seq 1 10); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
      done
      kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null
      echo "Stopped $name (pid $pid)."
    else
      echo "$name was not running (stale pid $pid)."
    fi
    rm -f "$pidfile"
  else
    echo "No $name pid file."
  fi
}

stop_one proxy
stop_one server
