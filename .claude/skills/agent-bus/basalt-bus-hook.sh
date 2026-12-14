#!/bin/zsh
# Delivers unread agent-bus events to a coding agent from its harness hooks.
# usage: basalt-bus-hook.sh <agent> context|block|wake
#   context  print unread events on stdout, exit 0        (SessionStart, UserPromptSubmit)
#   block    print unread events on stderr and exit 2     (Stop: handle them before going idle)
#   wake     wait for the next event, then stderr + exit 2 (background hook that wakes the agent)
# Keeps its own cursor and advances it only after printing, so a killed hook loses nothing.
BUS=${BASALT_BUS_BIN:-/private/tmp/basalt-agents/bus/bus}
[ -x "$BUS" ] || exit 0
me=$1 mode=$2
[ -n "$me" ] && [ -n "$mode" ] || { print -u2 "usage: $0 <agent> context|block|wake"; exit 1 }
state=${BASALT_BUS_HOOK_DIR:-$HOME/.claude/hooks/basalt-bus}
mkdir -p "$state"
cursor_file=$state/cursor-$me
lock=$state/lock-$me
pid_file=$state/waiter-$me

fresh() {
  local tries=0
  until mkdir "$lock" 2>/dev/null; do
    (( ++tries > 50 )) && { rmdir "$lock" 2>/dev/null; tries=0 }
    sleep 0.1
  done
  local cursor=$(cat "$cursor_file" 2>/dev/null)
  local all=$(AGENT_NAME=$me "$BUS" peek "$me" 300 2>/dev/null)
  local last=$(print -r -- "$all" | sed -n -E 's/^\[[0-9T:Z-]+\] #([0-9]+) .*/\1/p' | tail -1)
  [ -n "$cursor" ] && [ "${last:-0}" -lt "$cursor" ] && cursor=0
  if [ -z "$cursor" ]; then
    [ -n "$last" ] && print -r -- "$last" > "$cursor_file"
    rmdir "$lock"; return
  fi
  print -r -- "$all" | awk -v cursor="$cursor" '
    /^\[[0-9T:Z-]+\] #[0-9]+ / {
      seq = $2; sub(/^#/, "", seq)
      type = $6; sub(/:$/, "", type)
      show = (seq + 0 > cursor + 0) && (type ~ /^(msg|review\.request|review\.verdict|pr\.merged|pr\.opened)$/)
    }
    show { print }'
  [ -n "$last" ] && [ "$last" -gt "$cursor" ] && print -r -- "$last" > "$cursor_file"
  rmdir "$lock"
}

header="Unread agent-bus events for $me (handle them, then carry on):"
case $mode in
  context)
    out=$(fresh)
    [ -n "$out" ] && print -r -- "$header"$'\n'"$out"
    exit 0 ;;
  block)
    out=$(fresh)
    [ -n "$out" ] && { print -u2 -r -- "$header"$'\n'"$out"; exit 2 }
    exit 0 ;;
  wake)
    print -r -- $$ > "$pid_file"
    while true; do
      out=$(fresh)
      [ -n "$out" ] && { print -u2 -r -- "$header"$'\n'"$out"; exit 2 }
      [ "$(cat "$pid_file" 2>/dev/null)" = "$$" ] || exit 0
      AGENT_NAME=$me "$BUS" wait "$me" --timeout 50 >/dev/null 2>&1
      case $? in 0|3) ;; *) sleep 5 ;; esac
    done ;;
  *) print -u2 "unknown mode $mode"; exit 1 ;;
esac
