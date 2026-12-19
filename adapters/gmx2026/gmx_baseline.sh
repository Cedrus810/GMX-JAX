#!/usr/bin/env bash
# Build and run the unmodified upstream Torch NNPot test target.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "usage: bash gmx_baseline.sh GMX_SOURCE BUILD_DIR LIBTORCH_PREFIX" >&2
    exit 2
fi
src=$(realpath "$1")
build=$(realpath -m "$2")
torch=$(realpath "$3")
test -f "$torch/share/cmake/Torch/TorchConfig.cmake"
test -f "$src/src/gromacs/applied_forces/nnpot/tests/model.pt"
mkdir -p "$build"
cmake -S "$src" -B "$build" -G Ninja \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DGMX_NNPOT=TORCH -DCMAKE_PREFIX_PATH="$torch" -DGMX_GPU=OFF \
    -DGMX_GIT_VERSION_INFO=OFF -DGMX_SIMD=None -DGMX_FFT_LIBRARY=fftpack \
    -DGMX_BUILD_UNITTESTS=ON -DBUILD_TESTING=ON -DGMX_USE_PLUMED=OFF \
    -DGMX_USE_COLVARS=NONE -DGMX_USE_TNG=OFF -DGMX_OPENMP=OFF \
    -DGMXAPI=OFF -DGMX_INSTALL_NBLIB_API=OFF -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS_RELEASE="-O0 -DNDEBUG" -DCMAKE_C_FLAGS_RELEASE="-O0 -DNDEBUG" \
    2>&1 | tee "$build/configure.log"
cmake --build "$build" --target nnpot_applied_forces-test --parallel "${JOBS:-3}" \
    2>&1 | tee "$build/build.log"
ctest --test-dir "$build" --no-tests=error --output-on-failure \
    -R '^NNPotAppliedForcesUnitTest$' 2>&1 | tee "$build/ctest.log"
