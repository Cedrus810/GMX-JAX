#pragma once
// Minimal CUDA driver API, resolved from libcuda.so.1 at run time. cudaStream_t
// and cudaEvent_t handles from the CUDA runtime are the same objects.
#include <dlfcn.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

struct CudaDriver {
    using Ptr = unsigned long long;
    using Handle = void*;
    int (*init)(unsigned);
    int (*deviceGet)(int*, int);
    int (*primaryRetain)(Handle*, int);
    int (*push)(Handle);
    int (*pop)(Handle*);
    int (*eventCreate)(Handle*, unsigned);
    int (*eventDestroy)(Handle);
    int (*eventRecord)(Handle, Handle);
    int (*eventSynchronize)(Handle);
    int (*streamCreate)(Handle*, unsigned);
    int (*streamDestroy)(Handle);
    int (*streamSynchronize)(Handle);
    int (*streamWaitEvent)(Handle, Handle, unsigned);
    int (*copyDtoD)(Ptr, Ptr, size_t, Handle);
    int (*copyHtoD)(Ptr, const void*, size_t, Handle);
    int (*copyDtoH)(void*, Ptr, size_t, Handle);
    int (*memAlloc)(Ptr*, size_t);
    int (*memFree)(Ptr);
    int (*memInfo)(size_t*, size_t*);
    int (*errorName)(int, const char**);

    void check(int code, const char* what) const {
        if (!code) return;
        const char* name = nullptr;
        errorName(code, &name);
        throw std::runtime_error(std::string(what) + ": " + (name ? name : "CUDA error"));
    }
    static const CudaDriver& get() {
        static const CudaDriver driver = open();
        return driver;
    }
    // Primary context of the single visible device, shared with GROMACS and PJRT.
    static Handle primaryContext() {
        const auto& cu = get();
        int device = 0;
        Handle context = nullptr;
        cu.check(cu.deviceGet(&device, 0), "cuDeviceGet");
        cu.check(cu.primaryRetain(&context, device), "cuDevicePrimaryCtxRetain");
        return context;
    }

private:
    static CudaDriver open() {
        void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) throw std::runtime_error(dlerror());
        CudaDriver d{};
        auto load = [&](auto& f, const char* name) {
            f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(lib, name));
            if (!f) throw std::runtime_error(std::string("missing ") + name);
        };
        load(d.init, "cuInit");
        load(d.deviceGet, "cuDeviceGet");
        load(d.primaryRetain, "cuDevicePrimaryCtxRetain");
        load(d.push, "cuCtxPushCurrent_v2");
        load(d.pop, "cuCtxPopCurrent_v2");
        load(d.eventCreate, "cuEventCreate");
        load(d.eventDestroy, "cuEventDestroy_v2");
        load(d.eventRecord, "cuEventRecord");
        load(d.eventSynchronize, "cuEventSynchronize");
        load(d.streamCreate, "cuStreamCreate");
        load(d.streamDestroy, "cuStreamDestroy_v2");
        load(d.streamSynchronize, "cuStreamSynchronize");
        load(d.streamWaitEvent, "cuStreamWaitEvent");
        load(d.copyDtoD, "cuMemcpyDtoDAsync_v2");
        load(d.copyHtoD, "cuMemcpyHtoDAsync_v2");
        load(d.copyDtoH, "cuMemcpyDtoHAsync_v2");
        load(d.memAlloc, "cuMemAlloc_v2");
        load(d.memFree, "cuMemFree_v2");
        load(d.memInfo, "cuMemGetInfo_v2");
        load(d.errorName, "cuGetErrorName");
        d.check(d.init(0), "cuInit");
        return d;
    }
};
