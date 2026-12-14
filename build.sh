#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if ! xcrun metal --version >/dev/null 2>&1; then
  echo "Install Xcode's Metal toolchain with xcodebuild -downloadComponent MetalToolchain" >&2
  exit 1
fi
swift build -c release --product Basalt -j "${BUILD_JOBS:-4}"
./scripts/build_metal.swift
products="$(swift build -c release --show-bin-path)"
test -x "$products/Basalt" && test -s "$products/mlx.metallib" || {
  echo "Missing Basalt or mlx.metallib in $products" >&2
  exit 1
}
"$products/Basalt" --version
echo "Ready. Run ./start.sh to start Qwen4 chat."
