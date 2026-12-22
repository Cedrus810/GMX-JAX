// fp32 device path against the Torch reference frames, then a free-running loop.
// usage: nnpot_gpu_replay PLUGIN PACKAGE efs.vectors [LOOP_STEPS]
// Coordinates and forces stay in device memory. Host copies here are test I/O.
#include "gmx_nnpot_aot.h"
#include "cuda_driver.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

static std::vector<char> slurp(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    return {std::istreambuf_iterator<char>(f), {}};
}
static void ok(gmx_nnpot_aot_status_t s) {
    if (s) throw std::runtime_error(gmx_nnpot_aot_last_error());
}
static void expect(gmx_nnpot_aot_status_t got, gmx_nnpot_aot_status_t want, const char* what) {
    if (got != want)
        throw std::runtime_error(std::string(what) + ": status " + std::to_string(got) + ", " + gmx_nnpot_aot_last_error());
}
int main(int argc, char** v) try {
    if (argc < 4) throw std::runtime_error("usage: nnpot_gpu_replay PLUGIN PACKAGE VECTORS [LOOP_STEPS]");
    using Clock = std::chrono::steady_clock;
    const auto package = slurp(v[2]), vectors = slurp(v[3]);
    const char* at = vectors.data();
    auto take = [&](void* to, size_t n) {
        if (at + n > vectors.data() + vectors.size()) throw std::runtime_error("short vectors");
        std::memcpy(to, at, n); at += n;
    };
    uint32_t head[4];
    take(head, sizeof head);
    const uint32_t n = head[0], c = head[1], frames = head[3];

    const auto& cu = CudaDriver::get();
    void* context = CudaDriver::primaryContext();
    cu.check(cu.push(context), "context");
    void *stream, *xReady, *done;
    cu.check(cu.streamCreate(&stream, 0), "stream");
    cu.check(cu.eventCreate(&xReady, 2), "event");
    cu.check(cu.eventCreate(&done, 2), "event");
    CudaDriver::Ptr x, out;  // out holds E, F and strain, written separately
    cu.check(cu.memAlloc(&x, 12 * n), "alloc");
    cu.check(cu.memAlloc(&out, 4 * (10 + 3 * n)), "alloc");

    const auto t0 = Clock::now();
    gmx_nnpot_aot_handle_t* handle = nullptr;
    gmx_nnpot_aot_load_args_t load{sizeof load, GMX_NNPOT_AOT_ABI_MAJOR, GMX_NNPOT_AOT_ABI_MINOR, v[1],
                                   package.data(), package.size(), 0, 1, &handle};
    ok(gmx_nnpot_aot_load(&load));
    gmx_nnpot_aot_binding_t* binding = nullptr;
    gmx_nnpot_aot_bind_args_t bind{sizeof bind, handle, n, c, 7, stream, &binding};
    ok(gmx_nnpot_aot_bind(&bind));
    gmx_nnpot_aot_package_info_t info{};
    info.struct_size = sizeof info;
    ok(gmx_nnpot_aot_package_info(package.data(), package.size(), &info));
    if (info.precision != GMX_NNPOT_AOT_DTYPE_F32 || info.num_atoms != n || info.edge_capacity != c)
        throw std::runtime_error("package does not match the vectors");
    std::printf("load_ms=%.1f\n", std::chrono::duration<double, std::milli>(Clock::now() - t0).count());

    std::vector<double> x64(3 * n), box64(9), ref(10 + 3 * n);
    std::vector<float> x32(3 * n), box(9), got(10 + 3 * n);
    std::vector<int32_t> src(c + 1), dst(c + 1), image(3 * (c + 1));
    auto at32 = [&](size_t offset) { return reinterpret_cast<float*>(out + 4 * offset); };
    gmx_nnpot_aot_graph_t graph{sizeof graph, 0, src.data(), dst.data(), image.data()};
    gmx_nnpot_aot_step_t step{sizeof step, reinterpret_cast<float*>(x), box.data(), at32(1), at32(0),
                              at32(1 + 3 * n), xReady, done};

    expect(gmx_nnpot_aot_launch(binding, &step), GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT, "launch without a graph");
    graph.num_edges = c + 1;
    expect(gmx_nnpot_aot_set_graph(binding, &graph), GMX_NNPOT_AOT_ERR_CAPACITY_EXCEEDED, "too many edges");
    graph.num_edges = c;
    src[0] = int32_t(n);
    expect(gmx_nnpot_aot_set_graph(binding, &graph), GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT, "bad atom index");

    std::vector<double> eErr;
    double fMax = 0, sMax = 0, relMax = 0;
    for (uint32_t frame = 0; frame < frames; ++frame) {
        uint32_t edges;
        take(&edges, 4);
        take(x64.data(), 24 * n); take(box64.data(), 72);
        if (edges > c) throw std::runtime_error("vectors exceed the capacity");
        take(src.data(), 4 * edges); take(dst.data(), 4 * edges); take(image.data(), 12 * edges);
        take(ref.data(), 8 * ref.size());
        std::copy(x64.begin(), x64.end(), x32.begin());
        std::copy(box64.begin(), box64.end(), box.begin());
        cu.check(cu.copyHtoD(x, x32.data(), 12 * n, stream), "upload frame");
        cu.check(cu.eventRecord(xReady, stream), "record");
        graph.num_edges = edges;
        ok(gmx_nnpot_aot_set_graph(binding, &graph));
        ok(gmx_nnpot_aot_launch(binding, &step));
        cu.check(cu.eventSynchronize(done), "wait");
        cu.check(cu.copyDtoH(got.data(), out, 4 * got.size(), stream), "read back");
        cu.check(cu.streamSynchronize(stream), "read back");
        double d2 = 0, r2 = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) throw std::runtime_error("non-finite output");
            const double d = std::abs(got[i] - ref[i]);
            if (i == 0) eErr.push_back(d / n);
            else if (i <= 3 * n) { fMax = std::max(fMax, d); d2 += d * d; r2 += ref[i] * ref[i]; }
            else sMax = std::max(sMax, d);
        }
        relMax = std::max(relMax, std::sqrt(d2 / r2));
    }
    std::sort(eErr.begin(), eErr.end());
    std::printf("frames=%u E_p99=%.3e kJ/mol/atom F_relL2_max=%.3e F_max=%.3e kJ/mol/nm strain_max=%.3e kJ/mol\n",
                frames, eErr[size_t(std::ceil(0.99 * frames)) - 1], relMax, fMax, sMax);

    const int steps = argc > 4 ? std::atoi(v[4]) : 0;
    if (steps > 0) {
        size_t before, after, total;
        double enqueue = 0;
        const auto start = Clock::now();
        for (int i = 0; i < steps; ++i) {
            if (i == steps / 10) cu.check(cu.memInfo(&before, &total), "memory");
            cu.check(cu.eventRecord(xReady, stream), "record");
            ok(gmx_nnpot_aot_launch(binding, &step));
        }
        enqueue = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        cu.check(cu.streamSynchronize(stream), "loop");
        const double all = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        cu.check(cu.memInfo(&after, &total), "memory");
        const auto last = got;
        cu.check(cu.copyDtoH(got.data(), out, 4 * got.size(), stream), "read back");
        cu.check(cu.streamSynchronize(stream), "read back");
        double drift = 0;
        for (size_t i = 0; i < got.size(); ++i) drift = std::max(drift, double(std::abs(got[i] - last[i])));
        std::printf("loop steps=%d ms_per_step=%.3f host_ms_per_step=%.3f repeat_max_diff=%.3e device_growth=%lld used_MiB=%zu\n",
                    steps, all / steps, enqueue / steps, drift, (long long)before - (long long)after,
                    (total - after) >> 20);
    }
    gmx_nnpot_aot_release_binding(binding);
    gmx_nnpot_aot_release(handle);
    std::puts("DONE");
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "GPU_REPLAY_FAIL %s\n", e.what()); return 1; }
