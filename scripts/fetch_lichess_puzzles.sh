#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-$HOME/.basalt/puzzles/raw/lichess_mate2to5_w.csv}"
URL="${LICHESS_PUZZLE_URL:-https://database.lichess.org/lichess_db_puzzle.csv.zst}"

mkdir -p "$(dirname "$DEST")"
TMP="$(mktemp "${DEST}.tmp.XXXXXX")"
trap 'rm -f "$TMP"' EXIT

if ! command -v zstd >/dev/null 2>&1; then
  echo "error: zstd is required to stream $URL (install via: brew install zstd)" >&2
  exit 1
fi

curl -fsSL "$URL" | zstd -dc | awk -F',' '
  NR == 1 { print; next }
  ($8 ~ /(^| )mateIn[2345]( |$)/) { print }
' > "$TMP"

mv "$TMP" "$DEST"
echo "Saved forced mates (mateIn2..5) to $DEST ($(wc -l < "$DEST") lines)"
