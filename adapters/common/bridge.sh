#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "usage: bash bridge.sh SOURCE_TREE RUN_DIR PLUGIN cpu|cuda" >&2
    exit 2
fi
src=$(realpath "$1")
run=$(realpath "$2")
plugin=$(realpath "$3")
cd "$(dirname "$0")"
test -f "$run/PASS"
if [[ -f "$src/api/legacy/include/gromacs/utility/vectypes.h" ]]; then
    version=2026
    utility="$src/api/legacy/include"
else
    version=2027
    utility="$src/src/gromacs/utility/include"
fi
test -f "$utility/gromacs/utility/vectypes.h"
for double in 0 1; do
    exe="$run/bridge-$version-$double"
    g++ -std=c++20 -Wall -Wextra -O2 -DGMX_DOUBLE="$double" \
        -I../../runtime/include -I"$utility" -I"$src/src/gromacs/pbcutil/include" bridge_test.cpp \
        -L"$run" -lgmx_nnpot_aot_runtime -Wl,-rpath,'$ORIGIN' -o "$exe"
    echo "GROMACS $version"
    "$exe" "$plugin" "$4" "$run/pair-efs.pkg"
    if [[ -f "$run/mp.pkg" ]]; then "$exe" "$plugin" "$4" "$run/mp.pkg" "$run/mp/vectors"; fi
done
