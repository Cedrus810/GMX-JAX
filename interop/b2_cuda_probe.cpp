// B2 prototype: CUDA-owned device memory -> PJRT borrowed view -> CUDA kernel.
//
// This file intentionally uses only the PJRT C API and dynamically loaded CUDA
// symbols.  It can therefore be compiled on a host without the CUDA toolkit.
// The executable will fail with a precise diagnostic when the CUDA runtime,
// driver, or PJRT view API is unavailable.  The first version is synchronous
// at the host boundary: PJRT completion is awaited before the CUDA accumulator
// kernel is launched.  It does not claim asynchronous stream interoperability.
// The producer -> PJRT edge is ordered on the device: the producer stream
// records a CUDA event, and the stream obtained from the PJRT stream extension
// waits on it before CreateViewOfDeviceBuffer appends its ready event.

#include "pjrt_c_api.h"

#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#define ARGS(name, value) PJRT_##name##_Args value{}; \
    value.struct_size = PJRT_##name##_Args_STRUCT_SIZE

const PJRT_Api* g_api = nullptr;

// Copied from XLA 571b44e57674194ab441648fa3feb3f43e43ef2a
// xla/pjrt/c/pjrt_c_api_stream_extension.h (PJRT_API_STREAM_EXTENSION_VERSION 0).
// The upstream header includes "xla/pjrt/c/pjrt_c_api.h", which does not match
// the flat PJRT_INCLUDE_DIR layout used by run.sh.
struct PJRT_Get_Stream_For_External_Ready_Events_Args {
    size_t struct_size;
    PJRT_Device* device;
    intptr_t stream;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_Get_Stream_For_External_Ready_Events_Args, stream);
typedef PJRT_Error* PJRT_Get_Stream_For_External_Ready_Events(
    PJRT_Get_Stream_For_External_Ready_Events_Args* args);
struct PJRT_Wait_Until_Buffer_Ready_On_Stream_Args {
    size_t struct_size;
    intptr_t stream;
    PJRT_Buffer* buffer;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_Wait_Until_Buffer_Ready_On_Stream_Args, buffer);
typedef PJRT_Error* PJRT_Wait_Until_Buffer_Ready_On_Stream(
    PJRT_Wait_Until_Buffer_Ready_On_Stream_Args* args);
struct PJRT_Stream_Extension {
    PJRT_Extension_Base base;
    PJRT_Get_Stream_For_External_Ready_Events* get_stream;
    PJRT_Wait_Until_Buffer_Ready_On_Stream* wait_stream;
};

const PJRT_Stream_Extension* stream_extension() {
    for (auto* e = g_api->extension_start; e != nullptr; e = e->next)
        if (e->type == PJRT_Extension_Type_Stream)
            return reinterpret_cast<const PJRT_Stream_Extension*>(e);
    return nullptr;
}

void destroy_error(PJRT_Error* error) noexcept {
    if (!error || !g_api || !g_api->PJRT_Error_Destroy) return;
    ARGS(Error_Destroy, args);
    args.error = error;
    (void)g_api->PJRT_Error_Destroy(&args);
}

void check(PJRT_Error* error, const char* operation) {
    if (!error) return;
    ARGS(Error_Message, message);
    message.error = error;
    const char* text = "unknown PJRT error";
    size_t size = std::strlen(text);
    g_api->PJRT_Error_Message(&message);
    text = message.message;
    size = message.message_size;
    std::string detail(text, size);
    destroy_error(error);
    throw std::runtime_error(std::string(operation) + ": " + detail);
}

template <typename T>
void require(T condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::string read_file(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(file.good(), "cannot open input file");
    const auto end = file.tellg();
    require(end > 0 && end <= (std::streamoff)(256u << 20),
            "input file is empty or too large");
    std::string data((size_t)end, '\0');
    file.seekg(0);
    require((bool)file.read(data.data(), (std::streamsize)data.size()),
            "short input file");
    return data;
}

struct Plugin {
    void* library = nullptr;
    PJRT_Client* client = nullptr;
    PJRT_Device* device = nullptr;

    ~Plugin() {
        if (client && g_api) {
            ARGS(Client_Destroy, args);
            args.client = client;
            (void)g_api->PJRT_Client_Destroy(&args);
        }
        // XLA may have worker threads which still reference plugin symbols
        // until Client_Destroy returns.  Keep the DSO mapped until process exit.
    }

    void open(const char* path, const char* target) {
        require(path && path[0] == '/',
                "plugin path must be an absolute path");
        library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        require(library != nullptr, dlerror());
        auto get_api = reinterpret_cast<const PJRT_Api*(*)()>(
            dlsym(library, "GetPjrtApi"));
        require(get_api != nullptr, "PJRT plugin has no GetPjrtApi export");
        g_api = get_api();
        require(g_api && g_api->struct_size >= PJRT_Api_STRUCT_SIZE,
                "PJRT API table is truncated");
        require(g_api->pjrt_api_version.major_version == PJRT_API_MAJOR &&
                    g_api->pjrt_api_version.minor_version >= PJRT_API_MINOR,
                "PJRT API major/minor is older than this probe header");
        require(g_api->PJRT_Client_CreateViewOfDeviceBuffer != nullptr,
                "plugin does not provide CreateViewOfDeviceBuffer");
        require(g_api->PJRT_Buffer_OpaqueDeviceMemoryDataPointer != nullptr,
                "plugin does not provide OpaqueDeviceMemoryDataPointer");
        ARGS(Plugin_Initialize, init);
        check(g_api->PJRT_Plugin_Initialize(&init), "Plugin_Initialize");
        ARGS(Client_Create, create);
        check(g_api->PJRT_Client_Create(&create), "Client_Create");
        client = create.client;

        ARGS(Client_PlatformName, platform);
        platform.client = client;
        check(g_api->PJRT_Client_PlatformName(&platform), "Client_PlatformName");
        const std::string platform_name(platform.platform_name,
                                        platform.platform_name_size);
        require(target && platform_name == target,
                "PJRT target mismatch; no CPU fallback is allowed");

        ARGS(Client_AddressableDevices, devices);
        devices.client = client;
        check(g_api->PJRT_Client_AddressableDevices(&devices),
              "Client_AddressableDevices");
        require(devices.num_addressable_devices == 1,
                "set CUDA_VISIBLE_DEVICES to expose exactly one device");
        device = devices.addressable_devices[0];
        std::cout << "platform=" << platform_name << " PJRT=0."
                  << g_api->pjrt_api_version.minor_version << " devices=1\n";
    }
};

// Small subset of the CUDA Runtime API, resolved at run time so this probe can
// be compiled on CPU-only machines.
using CudaError = int;
using CudaStream = void*;
using CudaEvent = void*;
constexpr unsigned kCudaEventDisableTiming = 2;
constexpr CudaError kCudaSuccess = 0;

constexpr int kDeviceToHost = 2;

struct Cuda {
    void* library = nullptr;
    CudaError (*mem_info)(size_t*,size_t*) = nullptr;
    CudaError (*get_device_count)(int*) = nullptr;
    CudaError (*set_device)(int) = nullptr;
    CudaError (*malloc)(void**, size_t) = nullptr;
    CudaError (*free)(void*) = nullptr;
    CudaError (*memcpy_async)(void*, const void*, size_t, int, CudaStream) = nullptr;
    CudaError (*memset_async)(void*, int, size_t, CudaStream) = nullptr;
    CudaError (*stream_create)(CudaStream*) = nullptr;
    CudaError (*stream_destroy)(CudaStream) = nullptr;
    CudaError (*stream_synchronize)(CudaStream) = nullptr;
    CudaError (*stream_wait_event)(CudaStream, CudaEvent, unsigned) = nullptr;
    CudaError (*event_create)(CudaEvent*, unsigned) = nullptr;
    CudaError (*event_record)(CudaEvent, CudaStream) = nullptr;
    CudaError (*event_destroy)(CudaEvent) = nullptr;
    CudaError (*event_synchronize)(CudaEvent) = nullptr;
    CudaError (*malloc_host)(void**, size_t) = nullptr;
    CudaError (*free_host)(void*) = nullptr;
    const char* (*get_error_string)(CudaError) = nullptr;

    template <typename F>
    F symbol(const char* name) {
        auto value = reinterpret_cast<F>(dlsym(library, name));
        require(value != nullptr, name);
        return value;
    }

    void open() {
        const char* name = std::getenv("NNPOT_CUDART");
        require(name, "export NNPOT_CUDART or use run.sh");
        library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        require(library != nullptr,"cannot load selected libcudart");
        mem_info = symbol<CudaError (*)(size_t*,size_t*)>("cudaMemGetInfo");
        get_device_count = symbol<CudaError (*)(int*)>("cudaGetDeviceCount");
        set_device = symbol<CudaError (*)(int)>("cudaSetDevice");
        malloc = symbol<CudaError (*)(void**, size_t)>("cudaMalloc");
        free = symbol<CudaError (*)(void*)>("cudaFree");
        memcpy_async = symbol<CudaError (*)(void*, const void*, size_t, int,
                                            CudaStream)>("cudaMemcpyAsync");
        memset_async = symbol<CudaError (*)(void*, int, size_t, CudaStream)>(
            "cudaMemsetAsync");
        stream_create = symbol<CudaError (*)(CudaStream*)>("cudaStreamCreate");
        stream_destroy = symbol<CudaError (*)(CudaStream)>("cudaStreamDestroy");
        stream_synchronize = symbol<CudaError (*)(CudaStream)>(
            "cudaStreamSynchronize");
        stream_wait_event = symbol<CudaError (*)(CudaStream, CudaEvent, unsigned)>(
            "cudaStreamWaitEvent");
        event_create = symbol<CudaError (*)(CudaEvent*, unsigned)>(
            "cudaEventCreateWithFlags");
        event_record = symbol<CudaError (*)(CudaEvent, CudaStream)>("cudaEventRecord");
        event_destroy = symbol<CudaError (*)(CudaEvent)>("cudaEventDestroy");
        event_synchronize = symbol<CudaError (*)(CudaEvent)>("cudaEventSynchronize");
        malloc_host = symbol<CudaError (*)(void**, size_t)>("cudaMallocHost");
        free_host = symbol<CudaError (*)(void*)>("cudaFreeHost");
        get_error_string = symbol<const char* (*)(CudaError)>(
            "cudaGetErrorString");
    }

    void call(CudaError error, const char* operation) const {
        if (error == kCudaSuccess) return;
        const char* text = get_error_string ? get_error_string(error) : "unknown CUDA error";
        throw std::runtime_error(std::string(operation) + ": " + text);
    }
};

// Driver API declarations are kept local to avoid requiring cuda.h.
using CUresult = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
constexpr CUresult kCuSuccess = 0;

struct Driver {
    void* library = nullptr;
    CUresult (*init)(unsigned) = nullptr;
    CUresult (*ctx_get_current)(CUcontext*) = nullptr;
    CUresult (*module_load_data)(CUmodule*, const void*) = nullptr;
    CUresult (*module_get_function)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*launch_kernel)(CUfunction, unsigned, unsigned, unsigned,
                              unsigned, unsigned, unsigned, unsigned, CUstream,
                              void**, void**) = nullptr;
    CUresult (*module_unload)(CUmodule) = nullptr;

    template <typename F>
    F symbol(const char* name) {
        auto value = reinterpret_cast<F>(dlsym(library, name));
        require(value != nullptr, name);
        return value;
    }

    void open() {
        library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        require(library != nullptr, "cannot load libcuda.so.1");
        init = symbol<CUresult (*)(unsigned)>("cuInit");
        ctx_get_current = symbol<CUresult (*)(CUcontext*)>("cuCtxGetCurrent");
        module_load_data = symbol<CUresult (*)(CUmodule*, const void*)>(
            "cuModuleLoadData");
        module_get_function = symbol<CUresult (*)(CUfunction*, CUmodule,
                                                   const char*)>(
            "cuModuleGetFunction");
        launch_kernel = symbol<CUresult (*)(CUfunction, unsigned, unsigned,
                                            unsigned, unsigned, unsigned,
                                            unsigned, unsigned, CUstream, void**,
                                            void**)>("cuLaunchKernel");
        module_unload = symbol<CUresult (*)(CUmodule)>("cuModuleUnload");
        require(init(0) == kCuSuccess, "cuInit failed");
    }

    void call(CUresult result, const char* operation) const {
        if (result != kCuSuccess)
            throw std::runtime_error(std::string(operation) + " failed, CUDA driver code " +
                                     std::to_string(result));
    }
};

struct EventGuard {
    PJRT_Event* event = nullptr;
    ~EventGuard() noexcept {
        if (!event || !g_api) return;
        ARGS(Event_Destroy, destroy);
        destroy.event = event;
        (void)g_api->PJRT_Event_Destroy(&destroy);
    }
};

void wait_event(PJRT_Event* event) {
    require(event != nullptr, "PJRT returned a null event");
    EventGuard guard{event};
    ARGS(Event_Await, await);
    await.event = event;
    check(g_api->PJRT_Event_Await(&await), "Event_Await");
}

void on_delete(void*, void* user_arg) {
    static_cast<std::atomic<unsigned>*>(user_arg)->fetch_add(1,std::memory_order_release);
}

// CUDA kernels is JIT-loaded from PTX through the driver API. It performs
// device-side accumulation so the final value never goes through the host.
const char* accumulator_ptx() {
    return R"ptx(.version 7.0
.target sm_70
.address_size 64
.visible .entry produce(
    .param .u64 target_ptr,
    .param .u32 step_number,
    .param .u32 delay
) {
    .reg .b32 %r<5>;
    .reg .b64 %rd<4>;
    .reg .f32 %f;
    mov.u32 %r0, %tid.x;
    ld.param.u64 %rd0, [target_ptr];
    cvta.to.global.u64 %rd1, %rd0;
    ld.param.u32 %r1, [step_number];
    ld.param.u32 %r2, [delay];
    nanosleep.u32 %r2;
    mad.lo.u32 %r3, %r1, 8, %r0;
    cvt.rn.f32.u32 %f, %r3;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd1, %rd2;
    st.global.f32 [%rd3], %f;
    ret;
}
.visible .entry accum(
    .param .u64 out,
    .param .u64 input,
    .param .u32 n
) {
    .reg .pred %p;
    .reg .b32 %r<5>;
    .reg .b64 %rd<7>;
    .reg .f32 %f<3>;
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mad.lo.u32 %r0, %r1, %r2, %r0;
    ld.param.u32 %r3, [n];
    setp.ge.u32 %p, %r0, %r3;
    @%p bra DONE;
    ld.param.u64 %rd5, [out];
    ld.param.u64 %rd6, [input];
    cvta.to.global.u64 %rd0, %rd5;
    cvta.to.global.u64 %rd1, %rd6;
    mul.wide.u32 %rd2, %r0, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    ld.global.f32 %f1, [%rd4];
    add.f32 %f2, %f0, %f1;
    st.global.f32 [%rd3], %f2;
DONE:
    ret;
})ptx";
}

struct ExternalRefGuard {
    PJRT_Buffer* buffer = nullptr;
    ~ExternalRefGuard() noexcept {
        if (!buffer || !g_api) return;
        ARGS(Buffer_DecreaseExternalReferenceCount, decrease);
        decrease.buffer = buffer;
        (void)g_api->PJRT_Buffer_DecreaseExternalReferenceCount(&decrease);
    }
};

struct BufferGuard {
    PJRT_Buffer* buffer = nullptr;
    ~BufferGuard() {
        if (!buffer || !g_api) return;
        ARGS(Buffer_Destroy, destroy);
        destroy.buffer = buffer;
        (void)g_api->PJRT_Buffer_Destroy(&destroy);
    }
    PJRT_Buffer* release() { auto* value = buffer; buffer = nullptr; return value; }
};

// The executable is compiled and serialized by the B1 compile process.  This
// run-side probe only deserializes it and never calls PJRT_Client_Compile.
void load_and_run(Plugin& plugin, Cuda& cuda, Driver& driver,
                  const std::string& serialized, bool async_mode) {
    require(g_api->PJRT_Executable_DeserializeAndLoad != nullptr,
            "plugin does not implement PJRT_Executable_DeserializeAndLoad");
    ARGS(Executable_DeserializeAndLoad, deser);
    deser.client = plugin.client;
    deser.serialized_executable = serialized.data();
    deser.serialized_executable_size = serialized.size();
    check(g_api->PJRT_Executable_DeserializeAndLoad(&deser),
          "Executable_DeserializeAndLoad");

    struct LoadedGuard {
        PJRT_LoadedExecutable* executable = nullptr;
        ~LoadedGuard() {
            if (!executable || !g_api) return;
            ARGS(LoadedExecutable_Destroy, destroy);
            destroy.executable = executable;
            (void)g_api->PJRT_LoadedExecutable_Destroy(&destroy);
        }
    } loaded{deser.loaded_executable};

    ARGS(LoadedExecutable_GetExecutable,g);
    g.loaded_executable = loaded.executable;
    check(g_api->PJRT_LoadedExecutable_GetExecutable(&g),"GetExecutable");
    ARGS(Executable_OutputDimensions, dims);
    dims.executable = g.executable;
    check(g_api->PJRT_Executable_OutputDimensions(&dims),"OutputDimensions");
    ARGS(Executable_OutputElementTypes, types);
    types.executable = g.executable;
    check(g_api->PJRT_Executable_OutputElementTypes(&types),"OutputElementTypes");
    bool correct = dims.num_outputs==1 && dims.dim_sizes[0]==1 && dims.dims[0]==8 &&
                   types.num_output_types==1 && types.output_types[0]==PJRT_Buffer_Type_F32;
    ARGS(Executable_Destroy,free_exe);
    free_exe.executable=g.executable;
    check(g_api->PJRT_Executable_Destroy(&free_exe),"Executable_Destroy");
    require(correct,"expected exactly one f32[8] output");
    cuda.open();
    int count = 0;
    cuda.call(cuda.get_device_count(&count), "cudaGetDeviceCount");
    require(count == 1, "CUDA probe requires exactly one visible device");
    cuda.call(cuda.set_device(0), "cudaSetDevice");

    CudaStream producer=nullptr, consumer=nullptr;
    cuda.call(cuda.stream_create(&producer),"producer stream");
    cuda.call(cuda.stream_create(&consumer),"consumer stream");
    const auto* streams = stream_extension();
    require(streams != nullptr && streams->get_stream != nullptr,
            "plugin does not provide the PJRT stream extension");
    PJRT_Get_Stream_For_External_Ready_Events_Args ready_args{};
    ready_args.struct_size = PJRT_Get_Stream_For_External_Ready_Events_Args_STRUCT_SIZE;
    ready_args.device = plugin.device;
    check(streams->get_stream(&ready_args), "Get_Stream_For_External_Ready_Events");
    require(ready_args.stream != 0, "PJRT returned no external-ready stream");
    auto ready = reinterpret_cast<CudaStream>(ready_args.stream);
    CudaEvent produced[2]{};
    for (auto& event : produced)
        cuda.call(cuda.event_create(&event, kCudaEventDisableTiming), "producer event");
    driver.open();
    CUmodule module=nullptr;
    driver.call(driver.module_load_data(&module,accumulator_ptx()),"load PTX");
    CUfunction write=nullptr, add=nullptr;
    driver.call(driver.module_get_function(&write,module,"produce"),"producer function");
    driver.call(driver.module_get_function(&add,module,"accum"),"consumer function");

    constexpr size_t bytes=8*sizeof(float);
    void *source[2]{}, *sum[2]{};
    // Probe is a single process. Callback storage outlives every view and client.
    static std::atomic<unsigned> released[2]{};
    for(int slot=0;slot<2;++slot) {
        cuda.call(cuda.malloc(&source[slot],bytes),"allocate source");
        cuda.call(cuda.malloc(&sum[slot],bytes),"allocate sum");
    }
    size_t free_warm=0, free_end=0, total=0;
    uint32_t random=0x763135;
    const int64_t shape[]={8};
    const int64_t minorToMajor[]={0};
    PJRT_Buffer_MemoryLayout layout{};
    layout.struct_size=PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
    layout.type=PJRT_Buffer_MemoryLayout_Type_Tiled;
    layout.tiled.struct_size=PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
    layout.tiled.minor_to_major=minorToMajor;
    layout.tiled.minor_to_major_size=1;
    constexpr uint32_t steps=10000;
    using Clock=std::chrono::steady_clock;
    auto micros=[](Clock::time_point a, Clock::time_point b) {
        return (int64_t)std::chrono::duration_cast<std::chrono::microseconds>(b-a).count();
    };
    uint64_t host_waits=0;
    int64_t host_wait_us=0;
    const auto loop_start=Clock::now();
    if(async_mode) {
        // Every dependency inside a step is ordered on the device:
        //   producer --event--> PJRT ready stream --CreateView--> Execute
        //   output definition --wait_stream--> ready stream --event--> consumer
        //   consumer(step-2) --event--> producer(step) before source[slot] is rewritten.
        // The host blocks only when a slot is reused, on the consumer event of
        // step-2, to verify the pinned result and drop the output reference.
        require(streams->wait_stream != nullptr,
                "plugin stream extension has no wait_stream");
        struct Pending { PJRT_Buffer* output=nullptr; uint32_t step=0; bool used=false; };
        Pending pending[2]{};
        unsigned created[2]{};  // views created per slot, including the current step
        float* host[2]{};
        CudaEvent out_ready[2]{}, consumed[2]{};
        for(int slot=0;slot<2;++slot) {
            cuda.call(cuda.malloc_host(reinterpret_cast<void**>(&host[slot]),bytes),"pinned result");
            cuda.call(cuda.event_create(&out_ready[slot],kCudaEventDisableTiming),"output event");
            cuda.call(cuda.event_create(&consumed[slot],kCudaEventDisableTiming),"consumer event");
        }
        auto drop_output=[&](Pending& p) {
            // Destruction is reverse order: drop the external reference, then the handle.
            BufferGuard buffer{p.output};
            ExternalRefGuard ref{p.output};
            p.output=nullptr;
            p.used=false;
        };
        auto retire=[&](int slot) {
            auto& p=pending[slot];
            if(!p.used) return;
            const auto t0=Clock::now();
            const auto status=cuda.event_synchronize(consumed[slot]);
            host_wait_us+=micros(t0,Clock::now());
            ++host_waits;
            if(status!=kCudaSuccess) { drop_output(p); cuda.call(status,"consumer completion"); }
            const uint32_t done=p.step;
            drop_output(p);
            for(unsigned i=0;i<8;++i)
                if(host[slot][i]!=2.f*(done*8+i+1))
                    throw std::runtime_error("stale or incorrect result at step "+std::to_string(done));
            auto deadline=Clock::now()+std::chrono::seconds(5);
            const unsigned expected=done/2+1;
            while(released[slot].load(std::memory_order_acquire)<expected) {
                require(Clock::now()<deadline,"view release timed out");
                std::this_thread::yield();
            }
            // The current step's view of this slot may already be released.
            require(released[slot].load()<=created[slot],"duplicate release");
        };
        try {
            for(uint32_t step=0;step<steps;++step) {
                const auto slot=step%2;
                random=1664525u*random+1013904223u;
                uint32_t delay=random%10000;
                void* args[]={&source[slot],&step,&delay};
                if(pending[slot].used)
                    cuda.call(cuda.stream_wait_event(producer,consumed[slot],0),"producer waits consumer");
                driver.call(driver.launch_kernel(write,1,1,1,8,1,1,0,producer,args,nullptr),"produce");
                cuda.call(cuda.event_record(produced[slot],producer),"record produce");
                cuda.call(cuda.stream_wait_event(ready,produced[slot],0),"PJRT waits produce");
                PJRT_Buffer* output=nullptr;
                {
                    ARGS(Client_CreateViewOfDeviceBuffer, view);
                    view.client=plugin.client;
                    view.device=plugin.device;
                    view.device_buffer_ptr=source[slot];
                    view.dims=shape;
                    view.num_dims=1;
                    view.layout=&layout;
                    view.element_type=PJRT_Buffer_Type_F32;
                    view.stream=ready_args.stream;
                    view.on_delete_callback=on_delete;
                    view.on_delete_callback_arg=&released[slot];
                    check(g_api->PJRT_Client_CreateViewOfDeviceBuffer(&view),"CreateViewOfDeviceBuffer");
                    ++created[slot];
                    // Dropping the view handle is safe: PJRT keeps it until execution
                    // finishes and then calls on_delete.
                    BufferGuard input{view.buffer};
                    PJRT_Buffer* input_list[] = {input.buffer};
                    PJRT_Buffer** input_lists = input_list;
                    PJRT_Buffer** output_list = &output;
                    int64_t non_donatable[] = {0};
                    PJRT_ExecuteOptions options{};
                    options.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
                    options.non_donatable_input_indices = non_donatable;
                    options.num_non_donatable_input_indices = 1;
                    ARGS(LoadedExecutable_Execute, execute);
                    execute.executable = loaded.executable;
                    execute.options = &options;
                    execute.argument_lists = &input_lists;
                    execute.output_lists = &output_list;
                    execute.num_devices = 1;
                    execute.num_args = 1;
                    check(g_api->PJRT_LoadedExecutable_Execute(&execute),"LoadedExecutable_Execute");
                    require(output != nullptr, "PJRT returned no output buffer");
                }
                BufferGuard output_guard{output};
                ARGS(Buffer_IncreaseExternalReferenceCount, output_ref);
                output_ref.buffer = output;
                check(g_api->PJRT_Buffer_IncreaseExternalReferenceCount(&output_ref),
                      "Buffer_IncreaseExternalReferenceCount(output)");
                ExternalRefGuard output_ref_guard{output};
                ARGS(Buffer_OpaqueDeviceMemoryDataPointer, pointer);
                pointer.buffer = output;
                check(g_api->PJRT_Buffer_OpaqueDeviceMemoryDataPointer(&pointer),
                      "Buffer_OpaqueDeviceMemoryDataPointer(output)");
                require(pointer.device_memory_ptr != nullptr,
                        "PJRT output has no opaque CUDA device pointer");
                PJRT_Wait_Until_Buffer_Ready_On_Stream_Args wait{};
                wait.struct_size = PJRT_Wait_Until_Buffer_Ready_On_Stream_Args_STRUCT_SIZE;
                wait.stream = ready_args.stream;
                wait.buffer = output;
                check(streams->wait_stream(&wait), "Wait_Until_Buffer_Ready_On_Stream");
                cuda.call(cuda.event_record(out_ready[slot],ready),"record output ready");
                cuda.call(cuda.stream_wait_event(consumer,out_ready[slot],0),"consumer waits output");
                // Host verification of step-2 must finish before host[slot] is overwritten.
                retire(slot);
                auto* output_ptr = pointer.device_memory_ptr;
                uint32_t n=8;
                void* params[]={&sum[slot],&output_ptr,&n};
                cuda.call(cuda.memset_async(sum[slot],0,bytes,consumer),"clear sum");
                for(int k=0;k<2;++k)
                    driver.call(driver.launch_kernel(add,1,1,1,32,1,1,0,consumer,params,nullptr),"accum");
                cuda.call(cuda.memcpy_async(host[slot],sum[slot],bytes,kDeviceToHost,consumer),"verify D2H");
                cuda.call(cuda.event_record(consumed[slot],consumer),"record consumer");
                // Ownership of the buffer handle and the external reference moves to pending.
                output_ref_guard.buffer=nullptr;
                output_guard.buffer=nullptr;
                pending[slot]={output,step,true};
                if(step==999) cuda.call(cuda.mem_info(&free_warm,&total),"memory sample");
            }
            for(int slot=0;slot<2;++slot) retire((int)((steps+slot)%2));
        } catch (...) {
            (void)cuda.stream_synchronize(consumer);
            (void)cuda.stream_synchronize(producer);
            for(auto& p:pending) if(p.used) drop_output(p);
            throw;
        }
        for(int slot=0;slot<2;++slot) {
            cuda.call(cuda.free_host(host[slot]),"free pinned result");
            cuda.call(cuda.event_destroy(out_ready[slot]),"release output event");
            cuda.call(cuda.event_destroy(consumed[slot]),"release consumer event");
        }
    } else
    for(uint32_t step=0;step<steps;++step) {
        const auto slot=step%2;
        random=1664525u*random+1013904223u;
        uint32_t delay=random%10000;
        void* args[]={&source[slot],&step,&delay};
        driver.call(driver.launch_kernel(write,1,1,1,8,1,1,0,producer,args,nullptr),"produce");
        cuda.call(cuda.event_record(produced[slot],producer),"record produce");
        cuda.call(cuda.stream_wait_event(ready,produced[slot],0),"PJRT waits produce");
        cuda.call(cuda.memset_async(sum[slot],0,bytes,consumer),"clear sum");
        {
            ARGS(Client_CreateViewOfDeviceBuffer, view);
            view.client=plugin.client;
            view.device=plugin.device;
            view.device_buffer_ptr=source[slot];
            view.dims=shape;
            view.num_dims=1;
            view.layout=&layout;
            view.element_type=PJRT_Buffer_Type_F32;
            view.stream=ready_args.stream;
            view.on_delete_callback=on_delete;
            view.on_delete_callback_arg=&released[slot];
            check(g_api->PJRT_Client_CreateViewOfDeviceBuffer(&view),"CreateViewOfDeviceBuffer");
            BufferGuard input{view.buffer};
            PJRT_Buffer* input_list[] = {input.buffer};
            PJRT_Buffer** input_lists = input_list;
            PJRT_Buffer* output = nullptr;
            PJRT_Buffer** output_list = &output;
            int64_t non_donatable[] = {0};
            PJRT_ExecuteOptions options{};
            options.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
            options.non_donatable_input_indices = non_donatable;
            options.num_non_donatable_input_indices = 1;
            PJRT_Event* completion = nullptr;
            ARGS(LoadedExecutable_Execute, execute);
            execute.executable = loaded.executable;
            execute.options = &options;
            execute.argument_lists = &input_lists;
            execute.output_lists = &output_list;
            execute.num_devices = 1;
            execute.num_args = 1;
            execute.device_complete_events = &completion;
            check(g_api->PJRT_LoadedExecutable_Execute(&execute),
                  "LoadedExecutable_Execute");
            require(output != nullptr, "PJRT returned no output buffer");
            BufferGuard output_guard{output};
            wait_event(completion);
            ExternalRefGuard output_ref_guard{};

            ARGS(Buffer_IncreaseExternalReferenceCount, output_ref);
            output_ref.buffer = output;
            check(g_api->PJRT_Buffer_IncreaseExternalReferenceCount(&output_ref),
                  "Buffer_IncreaseExternalReferenceCount(output)");
            output_ref_guard.buffer = output;
            ARGS(Buffer_OpaqueDeviceMemoryDataPointer, pointer);
            pointer.buffer = output;
            check(g_api->PJRT_Buffer_OpaqueDeviceMemoryDataPointer(&pointer),
                  "Buffer_OpaqueDeviceMemoryDataPointer(output)");
            require(pointer.device_memory_ptr != nullptr,
                    "PJRT output has no opaque CUDA device pointer");

            auto* output_ptr = pointer.device_memory_ptr;

            uint32_t n=8;
            void* params[]={&sum[slot],&output_ptr,&n};
            std::array<float,8> actual{};
            // Even a launch/copy error must drain the stream before dropping the output reference.
            try {
                for(int k=0;k<2;++k)
                    driver.call(driver.launch_kernel(add,1,1,1,32,1,1,0,consumer,params,nullptr),"accum");
                cuda.call(cuda.memcpy_async(actual.data(),sum[slot],bytes,kDeviceToHost,consumer),"verify D2H");
                cuda.call(cuda.stream_synchronize(consumer),"consumer completion");
            } catch (...) {
                (void)cuda.stream_synchronize(consumer);
                throw;
            }
            for(unsigned i=0;i<8;++i)
                if(actual[i]!=2.f*(step*8+i+1))
                    throw std::runtime_error("stale or incorrect result at step "+std::to_string(step));
        }
        auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
        unsigned expected=step/2+1;
        while(released[slot].load(std::memory_order_acquire)<expected) {
            require(std::chrono::steady_clock::now()<deadline,"view release timed out");
            std::this_thread::yield();
        }
        require(released[slot].load()==expected,"duplicate release");
        if(step==999) cuda.call(cuda.mem_info(&free_warm,&total),"memory sample");
    }
    cuda.call(cuda.mem_info(&free_end,&total),"memory sample");
    cuda.call(cuda.stream_synchronize(producer),"producer completion");
    const auto loop_us=micros(loop_start,Clock::now());
    for(int slot=0;slot<2;++slot) {
        cuda.call(cuda.free(source[slot]),"free source");
        cuda.call(cuda.free(sum[slot]),"free sum");
    }
    driver.call(driver.module_unload(module),"release PTX");
    for (auto event : produced) cuda.call(cuda.event_destroy(event),"release producer event");
    cuda.call(cuda.stream_destroy(consumer),"release consumer");
    cuda.call(cuda.stream_destroy(producer),"release producer");
    std::cout<<"PASS "<<(async_mode?"async":"synchronous")<<" steps="<<steps
             <<" slots=2 release_callbacks="
             <<released[0].load()+released[1].load()<<" validation_d2h_bytes="<<steps*bytes
             <<" device_used_delta_bytes="<<(int64_t(free_warm)-int64_t(free_end))
             <<" loop_us="<<loop_us;
    if(async_mode)
        std::cout<<" host_waits="<<host_waits<<" host_wait_us="<<host_wait_us;
    std::cout<<"\n";
}
} // namespace

int main(int argc,char** argv) try {
    require(argc==4 || (argc==5 && std::strcmp(argv[4],"async")==0),
            "usage: b2_cuda_probe PLUGIN cuda executable.bin [async]");
    Plugin plugin;
    plugin.open(argv[1],argv[2]);
    Cuda cuda;
    Driver driver;
    load_and_run(plugin,cuda,driver,read_file(argv[3]),argc==5);
    return 0;
} catch (const std::exception& error) {
    std::cerr<<"B2_FAIL "<<error.what()<<"\n";
    return 1;
}
