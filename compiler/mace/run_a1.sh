#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src=$PWD
mkdir -p "${A1_OUT:-../../out/mace}"
cd "${A1_OUT:-../../out/mace}"
mkdir -p results checkpoints
dir=$(mktemp -d "$PWD/results/a1.XXXXXX")
echo "A1 output: $dir"
exec > >(tee "$dir/run.log") 2>&1
export TMPDIR="$dir" MPLCONFIGDIR="$dir/mpl" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
(cd "$src" && echo '8608e5baaa4abbe64bfc1f9c72fd250568acd5c77a481c685f4632766a89a746  sources/mace.tar.gz' | sha256sum -c -)
(cd "$src" && echo '1eca49eae56f7c4bb1e9289ae6d287dc3ca51cf24e57826b945253f7cc37972b  sources/mace-jax.tar.gz' | sha256sum -c -)
for lib in mace mace-jax; do tar -xzf "$src/sources/$lib.tar.gz" -C "$dir"; done
if [[ -n ${A1_SITE:-} ]]; then
    py=python
    site=$(realpath "$A1_SITE")
    [[ -d $site ]] || exit 1
else
    py="$PWD/.venv/bin/python"
    if [[ ! -x $py ]]; then python3.14 -m venv .venv; fi
    "$py" -m pip install --no-cache-dir --no-deps -r "$src/linux-py314.txt"
    site=
fi
export PYTHONPATH="$dir/mace:$dir/mace-jax${site:+:$site}"
checkpoint="$PWD/checkpoints/mp-small.model"
if [[ ! -e "$checkpoint" ]]; then
    curl -fLsS --retry 2 https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model -o "$dir/download"
    echo "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736  $dir/download" | sha256sum -c -
    mv -n "$dir/download" "$checkpoint"
fi
echo "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736  $checkpoint" | sha256sum -c -
# e3nn 0.4.4 imports its bundled constants with the legacy Torch loader.
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$py" -u "$src/a1_parity.py" --allow-pickle \
    --checkpoint "$checkpoint" --output "$dir" --frames "${A1_FRAMES:-100}" --export-aot
touch "$dir/PASS"
echo "PASS A1 diagnostic: $dir/parity.json"
