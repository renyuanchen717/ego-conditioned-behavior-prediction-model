#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
build="$here/../../../runtime-output/sub100-native-build"
mkdir -p "$build"
digest=$(sha256sum "$here/broadphase.cpp" | cut -d' ' -f1)
export VE_TTC_BROADPHASE="$build/ttc-$digest.so"
if ! test -f "$VE_TTC_BROADPHASE"; then
  tmp=$(mktemp "$build/.ttc.XXXXXXXX")
  trap 'rm -f "$tmp"' EXIT
  g++ -std=c++17 -O3 -fPIC -ffp-contract=off -shared "$here/broadphase.cpp" -o "$tmp"
  ln "$tmp" "$VE_TTC_BROADPHASE"
fi
bash "$here/fused_planning.sh" "$1"
