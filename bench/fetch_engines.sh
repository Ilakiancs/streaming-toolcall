#!/usr/bin/env bash
# Fetch the vLLM 0.34.0 and SGLang 1.0.0 Linux wheels (pure-Python parser code), verify sha256, unpack.
set -euo pipefail
cd "$(dirname "$0")/../.engines"
fetch() {  # name sha256
  local url; url=$(curl -fsSL "https://pypi.org/pypi/$3/$4/json" | python3 -c "import json,sys; print([f['url'] for f in json.load(sys.stdin)['urls'] if f['filename']==sys.argv[1]][0])" "$1")
  [ -f "$1" ] || { curl -fsSL --retry 3 -o "$1.part" "$url"; mv "$1.part" "$1"; }
  [ "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$2" ] || { echo "sha256 mismatch: $1"; rm -f "$1"; exit 1; }
  echo "verified $1"
  local dir="src-$3"; [ -d "$dir" ] || { unzip -q "$1" -d "$dir.tmp"; mv "$dir.tmp" "$dir"; }
}
fetch vllm-0.34.0-cp38-abi3-manylinux_2_28_aarch64.whl 7d96231fc141ad4b3a441292b77362b285b335ca7d1b0e2ab441d4ebde82f405 vllm 0.34.0
fetch sglang-1.0.0-cp312-cp312-manylinux_2_34_aarch64.whl c5578649fe2bf628cfc566886a53af5464b964cb42cacfdd4e8fe3580a38b6d2 sglang 1.0.0
