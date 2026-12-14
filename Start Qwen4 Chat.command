#!/bin/bash
# Double-click me to START the Qwen4 chat stack.
# (Terminal opens, loads the model — takes a minute or two — then shows the URL.)
cd "$(dirname "$0")" || exit 1
./start.sh
status=$?
echo
if [ "$status" -eq 0 ]; then
  echo "Chat stack is running — open http://127.0.0.1:8090 in your browser."
else
  echo "Start failed (exit $status). Check server.log / proxy.log in this folder."
fi
echo
read -n 1 -r -p "Press any key to close this window…" _ || true
