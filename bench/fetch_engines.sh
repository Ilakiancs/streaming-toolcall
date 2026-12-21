#!/usr/bin/env bash
# Fetch the vLLM 0.34.0 and SGLang 1.0.0 Linux wheels (pure-Python parser code), verify sha256, unpack, and create
# one virtual environment per engine with the pinned dependencies of bench/requirements-{vllm,sglang}.txt. The
# engine itself is put on the path with a .pth file, so its compiled extensions are never imported.
set -euo pipefail
cd "$(dirname "$0")/../.engines" 2>/dev/null || { mkdir -p "$(dirname "$0")/../.engines"; cd "$(dirname "$0")/../.engines"; }
fetch() {  # wheel sha256 package version
  local url; url=$(curl -fsSL "https://pypi.org/pypi/$3/$4/json" | python3 -c "import json,sys; print([f['url'] for f in json.load(sys.stdin)['urls'] if f['filename']==sys.argv[1]][0])" "$1")
  [ -f "$1" ] || { curl -fsSL --retry 3 -o "$1.part" "$url"; mv "$1.part" "$1"; }
  [ "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$2" ] || { echo "sha256 mismatch: $1"; rm -f "$1"; exit 1; }
  echo "verified $1"
  local dir="src-$3"; [ -d "$dir" ] || { unzip -q "$1" -d "$dir.tmp"; mv "$dir.tmp" "$dir"; }
}
venv() {  # package
  local v="venv-$1"
  [ -d "$v" ] || uv venv -q -p 3.12 "$v"
  uv pip install -q --python "$v/bin/python" -r "../bench/requirements-$1.txt"
  echo "$PWD/src-$1" > "$("$v/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/sc_$1.pth"
  echo "ready $v: $("$v/bin/python" -c "import $1; print($1.__version__)" 2>/dev/null | tail -1)"
}
fetch vllm-0.34.0-cp38-abi3-manylinux_2_28_aarch64.whl 7d96231fc141ad4b3a441292b77362b285b335ca7d1b0e2ab441d4ebde82f405 vllm 0.34.0
fetch sglang-1.0.0-cp312-cp312-manylinux_2_34_aarch64.whl c5578649fe2bf628cfc566886a53af5464b964cb42cacfdd4e8fe3580a38b6d2 sglang 1.0.0
venv vllm
venv sglang
