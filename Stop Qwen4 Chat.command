#!/bin/bash
# Double-click me to STOP the Qwen4 chat stack.
cd "$(dirname "$0")" || exit 1
./stop.sh
echo
read -n 1 -r -p "Press any key to close this window…" _ || true
