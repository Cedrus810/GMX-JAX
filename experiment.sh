#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${RECONVERT:-0} == 1 ]]; then
    out=$(realpath -m "${GMX_JAX_OUT:-$PWD/out}")
    mkdir -p "$out"
    log=$(mktemp "$out/conversion.XXXXXX")
    A1_OUT="$out/mace" bash compiler/mace/run_a1.sh | tee "$log"
    MACE_AOT=$(sed -n 's/^A1 output: //p' "$log")
elif [[ -z ${MACE_AOT:-} ]]; then
    MACE_AOT="$PWD/tests/cross_version/prepared"
    (cd "$MACE_AOT" && sha256sum -c SHA256SUMS)
fi
export MACE_AOT
exec bash run.sh "${1:-cpu}"
