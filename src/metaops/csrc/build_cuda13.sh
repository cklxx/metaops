#!/bin/bash
# Opt-in CUDA 13 build. Do not replace the CUDA 12 cache or symlink real SONAMEs.
# Usage: bash src/metaops/csrc/build_cuda13.sh OUTPUT_DIR [CUDA_13_INCLUDE]
set -euo pipefail
if [[ $(uname -s) != Linux ]]; then
    echo "The CUDA interposer requires Linux ELF LD_PRELOAD." >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
out=${1:?provide an output directory}
inc=${2:-$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib')+'/nvidia/cu13/include')")}
test -f "$inc/cuda_runtime_api.h" || { echo "Missing CUDA 13 headers in $inc" >&2; exit 2; }
mkdir -p "$out"
tmp=$(mktemp -d "$out/.cuda13.XXXXXX")
trap 'rm -f "$tmp/mock.map" "$tmp/libmetaops_cuda.so"; rmdir "$tmp"' EXIT
sed -e '/cuGetProcAddress\*/a\        cuGetExportTable;' -e 's/\.so\.12/.so.13/g' \
    "$src/metaops_cuda.map" > "$tmp/mock.map"
"${CC:-cc}" -O2 -Wall -Wextra -shared -fPIC -DMETAOPS_CUDA13 -I"$inc" \
    -Wl,--version-script="$tmp/mock.map" -Wl,-soname,libmetaops_cuda.so \
    "$src/metaops_cuda.c" "$src/props13.c" -o "$tmp/libmetaops_cuda.so" -ldl -lpthread -lm
mv "$tmp/libmetaops_cuda.so" "$out/"
