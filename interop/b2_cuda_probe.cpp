// B2 prototype: CUDA-owned device memory -> PJRT borrowed view -> CUDA kernel.
//
// This file intentionally uses only the PJRT C API and dynamically loaded CUDA
// symbols.  It can therefore be compiled on a host without the CUDA toolkit.
// The executable will fail with a precise diagnostic when the CUDA runtime,
// driver, or PJRT view API is unavailable.  The first version is synchronous
// at the host boundary: PJRT completion is awaited before the CUDA accumulator
// kernel is launched.  It does not claim asynchronous stream interoperability.

#include "pjrt_c_api.h"

#include <dlfcn.h>
#include <algorithm>
#include <array>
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
    if (g_api->PJRT_Error_Message(&message) == nullptr) {
        text = message.message;
        size = message.message_size;
    }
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
constexpr CudaError kCudaSuccess = 0;
constexpr int kHostToDevice = 1;
constexpr int kDeviceToHost = 2;

struct Cuda {
    void* library = nullptr;
    CudaError (*get_device_count)(int*) = nullptr;
    CudaError (*set_device)(int) = nullptr;
    CudaError (*malloc)(void**, size_t) = nullptr;
    CudaError (*free)(void*) = nullptr;
    CudaError (*memcpy_async)(void*, const void*, size_t, int, CudaStream) = nullptr;
    CudaError (*memset_async)(void*, int, size_t, CudaStream) = nullptr;
    CudaError (*stream_create)(CudaStream*) = nullptr;
    CudaError (*stream_destroy)(CudaStream) = nullptr;
    CudaError (*stream_synchronize)(CudaStream) = nullptr;
    const char* (*get_error_string)(CudaError) = nullptr;

    template <typename F>
    F symbol(const char* name) {
        auto value = reinterpret_cast<F>(dlsym(library, name));
        require(value != nullptr, name);
        return value;
    }

    void open() {
        const char* names[] = {"libcudart.so.12", "libcudart.so.13",
                               "libcudart.so"};
        for (const char* name : names) {
            library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
            if (library) break;
        }
        require(library != nullptr,
                "cannot load libcudart.so.12/.13/.so");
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
    CUresult (*ctx_synchronize)() = nullptr;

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
        ctx_synchronize = symbol<CUresult (*)()>("cuCtxSynchronize");
        require(init(0) == kCuSuccess, "cuInit failed");
    }

    void call(CUresult result, const char* operation) const {
        if (result != kCuSuccess)
            throw std::runtime_error(std::string(operation) + " failed, CUDA driver code " +
                                     std::to_string(result));
    }
};

void wait_event(PJRT_Event* event) {
    require(event != nullptr, "PJRT returned a null event");
    ARGS(Event_Await, await);
    await.event = event;
    check(g_api->PJRT_Event_Await(&await), "Event_Await");
    ARGS(Event_Destroy, destroy);
    destroy.event = event;
    check(g_api->PJRT_Event_Destroy(&destroy), "Event_Destroy");
}

void on_delete(void*, void* user_arg) {
    auto* count = static_cast<unsigned*>(user_arg);
    ++*count;
}

const char* built_in_module() {
    return R"mlir(module {
  func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    %c = stablehlo.constant dense<1.0> : tensor<8xf32>
    %r = stablehlo.add %arg0, %c : tensor<8xf32>
    return %r : tensor<8xf32>
  }
})mlir";
}

// One CUDA kernel is JIT-loaded from PTX through the driver API. It performs
// device-side accumulation so the final value never goes through the host.
const char* accumulator_ptx() {
    return R"ptx(.version 7.0
.target sm_70
.address_size 64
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
    cvta.to.global.u64 %rd0, out;
    cvta.to.global.u64 %rd1, input;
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

struct ExternalRefGuard {
    PJRT_Buffer* buffer = nullptr;
    explicit ExternalRefGuard(PJRT_Buffer* target, const char* label)
        : buffer(target) {
        ARGS(Buffer_IncreaseExternalReferenceCount, inc);
        inc.buffer = buffer;
        check(g_api->PJRT_Buffer_IncreaseExternalReferenceCount(&inc), label);
    }
    ~ExternalRefGuard() {
        if (!buffer || !g_api) return;
        ARGS(Buffer_DecreaseExternalReferenceCount, dec);
        dec.buffer = buffer;
        (void)g_api->PJRT_Buffer_DecreaseExternalReferenceCount(&dec);
    }
    ExternalRefGuard(const ExternalRefGuard&) = delete;
    ExternalRefGuard& operator=(const ExternalRefGuard&) = delete;
};

struct ExecutableGuard {
    PJRT_LoadedExecutable* executable = nullptr;
    ~ExecutableGuard() {
        if (!executable || !g_api || !g_api->PJRT_LoadedExecutable_Destroy) return;
        ARGS(LoadedExecutable_Destroy, destroy);
        destroy.executable = executable;
        (void)g_api->PJRT_LoadedExecutable_Destroy(&destroy);
    }
};

void compile_and_run(Plugin& plugin, Cuda& cuda, Driver& driver,
                     const std::string& module_text,
                     const std::string& compile_options) {
    PJRT_Program program{};
    program.struct_size = PJRT_Program_STRUCT_SIZE;
    program.code = const_cast<char*>(module_text.data());
    program.code_size = module_text.size();
    program.format = "mlir";
    program.format_size = 4;
    ARGS(Client_Compile, compile);
    compile.client = plugin.client;
    compile.program = &program;
    compile.compile_options = compile_options.data();
    compile.compile_options_size = compile_options.size();
    check(g_api->PJRT_Client_Compile(&compile), "Client_Compile");
    ExecutableGuard executable_guard{compile.executable};
    PJRT_LoadedExecutable* executable = executable_guard.executable;

    cuda.open();
    int count = 0;
    cuda.call(cuda.get_device_count(&count), "cudaGetDeviceCount");
    require(count == 1, "CUDA probe requires exactly one visible device");
    cuda.call(cuda.set_device(0), "cudaSetDevice");
    CudaStream stream = nullptr;
    cuda.call(cuda.stream_create(&stream), "cudaStreamCreate");
    auto destroy_stream = [&] { if (stream) cuda.call(cuda.stream_destroy(stream), "cudaStreamDestroy"); stream = nullptr; };

    void* device_input = nullptr;
    void* device_accum = nullptr;
    constexpr size_t count_values = 8;
    constexpr size_t bytes = count_values * sizeof(float);
    std::array<float, count_values> host_input{1,2,3,4,5,6,7,8};
    std::array<float, count_values> host_result{};
    try {
        cuda.call(cuda.malloc(&device_input, bytes), "cudaMalloc(input)");
        cuda.call(cuda.malloc(&device_accum, bytes), "cudaMalloc(accumulator)");
        cuda.call(cuda.memcpy_async(device_input, host_input.data(), bytes,
                                    kHostToDevice, stream), "cudaMemcpyAsync(H2D)");
        cuda.call(cuda.memset_async(device_accum, 0, bytes, stream),
                  "cudaMemsetAsync(accumulator)");

        unsigned delete_count = 0;
        {
            const int64_t dims[] = {static_cast<int64_t>(count_values)};
            ARGS(Client_CreateViewOfDeviceBuffer, view);
            view.client = plugin.client;
            view.device_buffer_ptr = device_input;
            view.dims = dims;
            view.num_dims = 1;
            view.element_type = PJRT_Buffer_Type_F32;
            view.device = plugin.device;
            view.on_delete_callback = on_delete;
            view.on_delete_callback_arg = &delete_count;
            view.stream = reinterpret_cast<intptr_t>(stream);
            check(g_api->PJRT_Client_CreateViewOfDeviceBuffer(&view),
                  "Client_CreateViewOfDeviceBuffer");
            BufferGuard input{view.buffer};

            // Keep raw pointer stable for the complete CUDA operation; donation is
            // explicitly forbidden below.
            ExternalRefGuard input_ref(input.buffer,
                                       "Buffer_IncreaseExternalReferenceCount(input)");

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
            execute.executable = executable;
            execute.options = &options;
            execute.argument_lists = &input_lists;
            execute.output_lists = &output_list;
            execute.num_devices = 1;
            execute.num_args = 1;
            execute.device_complete_events = &completion;
            check(g_api->PJRT_LoadedExecutable_Execute(&execute),
                  "LoadedExecutable_Execute");
            wait_event(completion);
            require(output != nullptr, "PJRT returned no output buffer");
            BufferGuard output_guard{output};
            ExternalRefGuard output_ref(output,
                                        "Buffer_IncreaseExternalReferenceCount(output)");
            ARGS(Buffer_OpaqueDeviceMemoryDataPointer, pointer);
            pointer.buffer = output;
            check(g_api->PJRT_Buffer_OpaqueDeviceMemoryDataPointer(&pointer),
                  "Buffer_OpaqueDeviceMemoryDataPointer(output)");
            require(pointer.device_memory_ptr != nullptr,
                    "PJRT output has no opaque CUDA device pointer");

            driver.open();
            driver.call(driver.ctx_synchronize(), "cuCtxSynchronize(before kernel)");
            CUcontext context = nullptr;
            driver.call(driver.ctx_get_current(&context), "cuCtxGetCurrent");
            require(context != nullptr, "CUDA runtime has no current driver context");
            CUmodule module = nullptr;
            driver.call(driver.module_load_data(&module, accumulator_ptx()),
                        "cuModuleLoadData");
            try {
                CUfunction function = nullptr;
                driver.call(driver.module_get_function(&function, module, "accum"),
                            "cuModuleGetFunction");
                auto* output_ptr = pointer.device_memory_ptr;
                auto* accumulator_ptr = device_accum;
                uint32_t n = count_values;
                void* kernel_args[] = {&accumulator_ptr, &output_ptr, &n};
                driver.call(driver.launch_kernel(function, 1, 1, 1, 32, 1, 1, 0,
                                                 reinterpret_cast<CUstream>(stream),
                                                 kernel_args, nullptr),
                            "cuLaunchKernel(accum #1)");
                driver.call(driver.launch_kernel(function, 1, 1, 1, 32, 1, 1, 0,
                                                 reinterpret_cast<CUstream>(stream),
                                                 kernel_args, nullptr),
                            "cuLaunchKernel(accum #2)");
                driver.call(driver.ctx_synchronize(), "cuCtxSynchronize(after kernel)");
            } catch (...) {
                (void)driver.module_unload(module);
                throw;
            }
            driver.call(driver.module_unload(module), "cuModuleUnload");
            cuda.call(cuda.memcpy_async(host_result.data(), device_accum, bytes,
                                        kDeviceToHost, stream), "cudaMemcpyAsync(D2H)");
            cuda.call(cuda.stream_synchronize(stream), "cudaStreamSynchronize(D2H)");
            for (size_t i = 0; i < count_values; ++i) {
                const float expected = 2.0f * (host_input[i] + 1.0f);
                require(host_result[i] == expected, "CUDA accumulator parity failure");
            }
        }
        // BufferGuard and ExternalRefGuard for borrowed input have now been destroyed.
        require(delete_count == 1,
                "borrowed-buffer delete callback did not fire exactly once before cudaFree");
        std::cout << "PASS cuda_write=1 pjrt_view=1 pjrt_execute=1 "
                  << "non_donatable=1 cuda_accumulate=2 max_error=0\n";
        destroy_stream();
        cuda.call(cuda.free(device_accum), "cudaFree(accumulator)");
        cuda.call(cuda.free(device_input), "cudaFree(input)");
        device_accum = device_input = nullptr;
    } catch (...) {
        if (device_accum) (void)cuda.free(device_accum);
        if (device_input) (void)cuda.free(device_input);
        destroy_stream();
        throw;
    }
}

}  // namespace

int main(int argc, char** argv) try {
    require(argc == 3 || argc == 5,
            "usage: b2_cuda_probe /abs/plugin.so cuda [module.mlir options.pb]");
    const char* plugin_path = argv[1];
    const char* target = argv[2];
    Plugin plugin;
    plugin.open(plugin_path, target);
    Cuda cuda;
    Driver driver;
    const std::string module = argc == 5 ? read_file(argv[3]) : built_in_module();
    const std::string options = argc == 5 ? read_file(argv[4]) : std::string();
    compile_and_run(plugin, cuda, driver, module, options);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "B2_FAIL " << error.what() << "\n";
    return 1;
}
