#!/usr/bin/env bash
set -Eeuo pipefail
ulimit -c 0
cd "$(dirname "$0")"
root=$PWD
mode=${1:-cpu}
case "$mode" in
    cpu) target=cpu ;;
    cuda12|cuda13) target=cuda; export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}" ;;
    *) echo "usage: bash run.sh cpu|cuda12|cuda13 [request.json]" >&2; exit 2 ;;
esac
[[ $# -le 2 ]] || exit 2
out=$(realpath -m "${GMX_JAX_OUT:-$root/out}")
mkdir -p "$out/.plugin" "$out/runs"
work=$(mktemp -d "$out/runs/$mode.XXXXXX")
cd "$out"
echo "Run directory: $work"
exec > >(tee "$work/run.log") 2>&1
stage=preflight
trap 'echo "FAIL stage=$stage line=$LINENO; see $work/run.log" >&2' ERR
die() { echo "FAIL stage=$stage: $*" >&2; exit 1; }
export TMPDIR=$work PYTHONDONTWRITEBYTECODE=1
[[ $(uname -sm) == "Linux x86_64" ]] || die "Linux x86_64 required"
for tool in gcc g++ cmake sha256sum; do command -v "$tool" >/dev/null || die "missing $tool"; done
echo '#include <openssl/evp.h>' | g++ -x c++ -E - >/dev/null || die "install OpenSSL development headers"
if [[ $target == cuda ]]; then
    command -v nvidia-smi >/dev/null || die "missing nvidia-smi"
    [[ -n $CUDA_VISIBLE_DEVICES && $CUDA_VISIBLE_DEVICES != *,* ]] || die "choose one GPU with CUDA_VISIBLE_DEVICES"
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    nvidia-smi --query-gpu=index,name,driver_version --format=csv
    for tool in ptxas nvlink; do
        if command -v "$tool" >/dev/null; then "$tool" --version; else echo "warning: $tool missing from PATH"; fi
    done
fi
g++ --version | head -1
stage=dependencies
fetch() {
    local url=$1 dest=$2 sum=$3
    if [[ ! -s $dest ]]; then
        command -v curl >/dev/null || die "install curl for first download"
        curl -fLsS --retry 2 "$url" -o "$work/download"
        echo "$sum  $work/download" | sha256sum -c -
        mv "$work/download" "$dest"
    fi
    echo "$sum  $dest" | sha256sum -c -
}
fetch https://raw.githubusercontent.com/openxla/xla/571b44e57674194ab441648fa3feb3f43e43ef2a/xla/pjrt/c/pjrt_c_api.h .plugin/pjrt_c_api.h 7aa9201370e18f9316e5b6a3745ef5abe07bc467929899aefdddb7511a1f6d5c
if [[ -n ${PJRT_PLUGIN:-} ]]; then
    plugin=$(realpath "$PJRT_PLUGIN")
    [[ -f $plugin ]] || die "missing PJRT_PLUGIN"
elif [[ $target == cpu ]]; then
    plugin="$out/.plugin/pjrt_c_api_cpu_v0.117.2_plugin.so"
    if [[ ! -s $plugin ]]; then
        fetch https://github.com/gomlx/pjrt-cpu-binaries/releases/download/v0.117.2/pjrt_cpu_linux_amd64.tar.gz .plugin/cpu.tgz 5adfe595a99e9f32e6395340b9616e5e7d477aea8dd5bd0155ea8d1ce0d01e4a
        tar -xzOf .plugin/cpu.tgz "$(basename "$plugin")" > "$work/$(basename "$plugin")"
        mv "$work/$(basename "$plugin")" "$plugin"
    fi
    echo "6c6304ff8005fe24e591b75008c65a01337e122e7b41eb18bb4bef93c96c4936  $plugin" | sha256sum -c -
else
    command -v unzip >/dev/null || die "install unzip or set PJRT_PLUGIN"
    if [[ $mode == cuda12 ]]; then
        url=https://files.pythonhosted.org/packages/98/be/73f5d45091fdd9ac3906411391d9d969e2b9c590128ac15bdc5e7bfa4041/jax_cuda12_pjrt-0.12.1-py3-none-manylinux_2_27_x86_64.whl
        hash=37e8f85c75dff29d5626e4a3a57124e2afdb641f79111fc4e462ecf66bbd1342
    else
        url=https://files.pythonhosted.org/packages/97/72/80256eb020c24ea3547184e535ed735b24f6aff1b7ccd0bdfa8754167a48/jax_cuda13_pjrt-0.12.1-py3-none-manylinux_2_27_x86_64.whl
        hash=d98d4a601453f21d3b385daea4a54b0b5b4ee61007c95b2029f7db0b2a7fbe87
    fi
    fetch "$url" ".plugin/$mode.whl" "$hash"
    plugin="$work/xla_cuda_plugin.so"
    unzip -p ".plugin/$mode.whl" "jax_plugins/xla_$mode/xla_cuda_plugin.so" > "$plugin"
fi
echo "PJRT_PLUGIN=$plugin"
sha256sum "$plugin"
stage=build
if command -v ninja >/dev/null && [[ -z ${CMAKE_GENERATOR:-} ]]; then export CMAKE_GENERATOR=Ninja; fi
cmake -S "$root" -B "$work/build" -DPJRT_INCLUDE_DIR="$out/.plugin" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/build" --parallel "${JOBS:-3}"
cp "$work/build/runtime/nnpot_pack" "$work/pack"
cp "$work/build/runtime/nnpot_replay" "$work/replay"
cp "$work/build/runtime/libgmx_nnpot_aot_runtime.so" "$work/"
stage=plugin
"$work/pack" "$plugin" "$target"
stage=B1
probe="$work/build/interop/b1_aot_probe"
"$probe" compile "$plugin" "$target" "$work/add.bin" "$root/interop/sample.mlir" "$root/interop/sample.options.pb"
mkdir "$work/cold"
(cd "$work/cold"; env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV HOME="$PWD" XDG_CACHE_HOME="$PWD" "$probe" run "$plugin" "$target" "$work/add.bin")
cd "$root"
if [[ $# == 2 ]]; then
    stage=prepare
    if [[ -d .deps/jax ]]; then export PYTHONPATH="$root/.deps"; fi
    python compiler/pair/prepare.py "$2" "$work/custom"
    cases=("$work/custom")
else
    cases=("$root/tests/cross_version/fixtures/pair" "$root/tests/cross_version/fixtures/multi")
fi
if [[ -n ${MACE_AOT:-} ]]; then
    mace=$(realpath "$MACE_AOT")
    test -f "$mace/PASS" || die "missing successful A1 conversion"
fi
cd "$work"
for fixture in "${cases[@]}"; do
    read -r n c < "$fixture/shape"
    for variant in ef efs; do
        name=$(basename "$fixture")-$variant
        strain=0
        if [[ $variant == efs ]]; then strain=1; fi
        stage="compile/$name"
        echo "$stage"
        ./pack "$plugin" "$target" "$fixture/$variant.mlir" "$fixture/options.pb" "$n" "$c" "$strain" "$name.pending"
        stage="replay/$name"
        mkdir "$name"
        cp "$fixture/$variant.vectors" "$name/vectors"
        (cd "$name"; env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV ../replay "$plugin" "$target" "../$name.pending" vectors)
        mv "$name.pending" "$name.pkg"
    done
done
if [[ -n ${MACE_AOT:-} ]]; then
    stage=compile/MP-small
    mp_mlir="$mace/efs.mlir"
    if [[ ! -f $mp_mlir && -f $mace/efs.mlir.gz ]]; then
        command -v gzip >/dev/null || die "missing gzip to unpack $mace/efs.mlir.gz"
        gzip -dc "$mace/efs.mlir.gz" > "$work/mp_efs.mlir"
        mp_mlir="$work/mp_efs.mlir"
    fi
    ./pack "$plugin" "$target" "$mp_mlir" "$mace/options.pb" 3 6 1 mp.pending --mp-small-ohh
    stage=replay/MP-small
    mkdir mp
    cp "$mace/efs.vectors" mp/vectors
    (cd mp; env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV ../replay "$plugin" "$target" ../mp.pending vectors)
    mv mp.pending mp.pkg
fi
sha256sum *.pkg libgmx_nnpot_aot_runtime.so replay pack > SHA256SUMS
echo "PASS target=$target host-reference only. Artifacts in $work"
touch PASS


if [[ $# == 1 ]]; then
    stage=hosts
    bash "$root/adapters/common/bridge.sh" "${GMX26:-$root/adapters/gmx2026/headers}" "$work" "$plugin" "$target"
    bash "$root/adapters/common/bridge.sh" "${GMX27:-$root/adapters/gmx2027/headers}" "$work" "$plugin" "$target"
    touch HOST_PASS
fi
if [[ ${INTEROP:-0} == 1 ]]; then
    stage=B2
    probe="$work/build/interop/b2_cuda_probe"
    args=("$plugin" cuda "$work/add.bin")
    if [[ $target == cpu ]]; then
        if "$probe" "${args[@]}" >cpu-negative.log 2>&1; then die "CPU accepted as CUDA"; fi
        grep -q 'PJRT target mismatch' cpu-negative.log
        echo "PASS CPU plugin rejected as CUDA target"
    else
        NNPOT_CUDART=libcudart.so.${mode#cuda} "$probe" "${args[@]}"
        NNPOT_CUDART=libcudart.so.${mode#cuda} "$probe" "${args[@]}" async
    fi
fi
echo "PASS experiment target=$target log=$work/run.log"
touch EXPERIMENT_PASS
