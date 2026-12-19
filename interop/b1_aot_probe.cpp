// B1 prototype: Cross-process PJRT AOT serialization & cold load probe.
//
// Mode 1 (compile):
//   b1_aot_probe compile /abs/plugin.so <target> <out_exec.bin> [module.mlir options.pb]
//   Runs PJRT_Client_Compile -> PJRT_LoadedExecutable_GetExecutable ->
//   PJRT_Executable_Serialize and writes the opaque serialized bytes to disk.
//
// Mode 2 (run):
//   b1_aot_probe run /abs/plugin.so <target> <in_exec.bin>
//   In a completely fresh process (no Python, no compilation cache, no MLIR),
//   runs PJRT_Executable_DeserializeAndLoad -> PJRT_LoadedExecutable_Execute
//   with zero calls to PJRT_Client_Compile.

#include "pjrt_c_api.h"

#include <dlfcn.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

#define ARGS(name, value) PJRT_##name##_Args value{}; \
    value.struct_size = PJRT_##name##_Args_STRUCT_SIZE

const PJRT_Api* g_api = nullptr;
PJRT_Client_Compile* original_compile = nullptr;
size_t compile_calls = 0;
PJRT_Error* counted_compile(PJRT_Client_Compile_Args* args) {
    ++compile_calls;
    return original_compile(args);
}

template <typename T>
void require(T condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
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
    if (message.message) {
        text = message.message;
        size = message.message_size;
    }
    std::string detail(text, size);
    destroy_error(error);
    throw std::runtime_error(std::string(operation) + ": " + detail);
}

std::string read_file(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(file.good(), "cannot open input file");
    const auto end = file.tellg();
    require(end > 0 && end <= (std::streamoff)(512u << 20),
            "input file is empty or too large");
    std::string data(static_cast<size_t>(end), '\0');
    file.seekg(0);
    require(static_cast<bool>(file.read(data.data(), static_cast<std::streamsize>(data.size()))),
            "short input file");
    return data;
}

void write_file(const char* path, const char* data, size_t size) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    require(file.good(), "cannot open output file");
    file.write(data, static_cast<std::streamsize>(size));
    require(file.good(), "failed writing serialized executable");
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

struct Plugin {
    void* library = nullptr;
    PJRT_Client* client = nullptr;
    PJRT_Device* device = nullptr;

    ~Plugin() {
        if (client && g_api && g_api->PJRT_Client_Destroy) {
            ARGS(Client_Destroy, args);
            args.client = client;
            (void)g_api->PJRT_Client_Destroy(&args);
        }
    }

    void open(const char* path, const char* target) {
        require(path && path[0] == '/', "plugin path must be an absolute path");
        library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        require(library != nullptr, dlerror());
        auto get_api = reinterpret_cast<const PJRT_Api* (*)()>(
            dlsym(library, "GetPjrtApi"));
        require(get_api != nullptr, "PJRT plugin has no GetPjrtApi export");
        g_api = get_api();
        require(g_api && g_api->struct_size >= PJRT_Api_STRUCT_SIZE,
                "PJRT API table is truncated");

        static PJRT_Api counted = *g_api;
        original_compile = counted.PJRT_Client_Compile;
        counted.PJRT_Client_Compile = counted_compile;
        g_api = &counted;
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
                "PJRT target mismatch; no fallback is allowed");

        ARGS(Client_AddressableDevices, devices);
        devices.client = client;
        check(g_api->PJRT_Client_AddressableDevices(&devices),
              "Client_AddressableDevices");
        require(devices.num_addressable_devices > 0 &&
                (platform_name == "cpu" || devices.num_addressable_devices == 1),
                "need a CPU device or exactly one visible GPU");
        device = devices.addressable_devices[0];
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

void mode_compile(Plugin& plugin, const char* out_path,
                  const std::string& module_text,
                  const std::string& compile_options) {
    require(g_api->PJRT_Executable_Serialize != nullptr,
            "plugin does not implement PJRT_Executable_Serialize");
    require(g_api->PJRT_LoadedExecutable_GetExecutable != nullptr,
            "plugin does not implement PJRT_LoadedExecutable_GetExecutable");

    const auto t0 = std::chrono::steady_clock::now();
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
    PJRT_LoadedExecutable* loaded = compile.executable;
    const auto t1 = std::chrono::steady_clock::now();

    ARGS(LoadedExecutable_GetExecutable, get_exec);
    get_exec.loaded_executable = loaded;
    check(g_api->PJRT_LoadedExecutable_GetExecutable(&get_exec),
          "LoadedExecutable_GetExecutable");
    PJRT_Executable* exec = get_exec.executable;

    ARGS(Executable_Serialize, ser);
    ser.executable = exec;
    check(g_api->PJRT_Executable_Serialize(&ser), "Executable_Serialize");
    write_file(out_path, ser.serialized_bytes, ser.serialized_bytes_size);
    const auto t2 = std::chrono::steady_clock::now();

    if (ser.serialized_executable_deleter && ser.serialized_executable) {
        ser.serialized_executable_deleter(ser.serialized_executable);
    }
    if (g_api->PJRT_Executable_Destroy) {
        ARGS(Executable_Destroy, destroy_exec);
        destroy_exec.executable = exec;
        (void)g_api->PJRT_Executable_Destroy(&destroy_exec);
    }
    if (g_api->PJRT_LoadedExecutable_Destroy) {
        ARGS(LoadedExecutable_Destroy, destroy_loaded);
        destroy_loaded.executable = loaded;
        (void)g_api->PJRT_LoadedExecutable_Destroy(&destroy_loaded);
    }

    const auto compile_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    const auto ser_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();
    std::cout << "B1_COMPILE_PASS bytes=" << ser.serialized_bytes_size
              << " compile_ms=" << compile_ms << " serialize_ms=" << ser_ms << "\n";
}

void mode_run(Plugin& plugin, const char* in_path) {
    require(g_api->PJRT_Executable_DeserializeAndLoad != nullptr,
            "plugin does not implement PJRT_Executable_DeserializeAndLoad");

    const std::string blob = read_file(in_path);
    const auto t0 = std::chrono::steady_clock::now();
    ARGS(Executable_DeserializeAndLoad, deser);
    deser.client = plugin.client;
    deser.serialized_executable = blob.data();
    deser.serialized_executable_size = blob.size();
    check(g_api->PJRT_Executable_DeserializeAndLoad(&deser),
          "Executable_DeserializeAndLoad");
    PJRT_LoadedExecutable* loaded = deser.loaded_executable;
    const auto t1 = std::chrono::steady_clock::now();

    std::array<float, 8> host_in{1, 2, 3, 4, 5, 6, 7, 8};
    const int64_t dims[] = {8};
    ARGS(Client_BufferFromHostBuffer, h2d);
    h2d.client = plugin.client;
    h2d.data = host_in.data();
    h2d.type = PJRT_Buffer_Type_F32;
    h2d.dims = dims;
    h2d.num_dims = 1;
    h2d.host_buffer_semantics =
        PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
    h2d.device = plugin.device;
    check(g_api->PJRT_Client_BufferFromHostBuffer(&h2d),
          "Client_BufferFromHostBuffer");
    if (h2d.done_with_host_buffer) wait_event(h2d.done_with_host_buffer);

    PJRT_Buffer* arg_list[] = {h2d.buffer};
    PJRT_Buffer** arg_lists = arg_list;
    PJRT_Buffer* out_buf = nullptr;
    PJRT_Buffer** out_list = &out_buf;
    PJRT_ExecuteOptions options{};
    options.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
    PJRT_Event* done = nullptr;

    const auto t2 = std::chrono::steady_clock::now();
    ARGS(LoadedExecutable_Execute, exec);
    exec.executable = loaded;
    exec.options = &options;
    exec.argument_lists = &arg_lists;
    exec.output_lists = &out_list;
    exec.num_devices = 1;
    exec.num_args = 1;
    exec.device_complete_events = &done;
    check(g_api->PJRT_LoadedExecutable_Execute(&exec),
          "LoadedExecutable_Execute");
    wait_event(done);
    const auto t3 = std::chrono::steady_clock::now();

    ARGS(Buffer_ElementType, type);
    type.buffer = out_buf;
    check(g_api->PJRT_Buffer_ElementType(&type), "Buffer_ElementType");
    ARGS(Buffer_Dimensions, shape);
    shape.buffer = out_buf;
    check(g_api->PJRT_Buffer_Dimensions(&shape), "Buffer_Dimensions");
    require(type.type == PJRT_Buffer_Type_F32 && shape.num_dims == 1 && shape.dims[0] == 8,
            "B1 requires an 8-element float32 output");
    std::array<float, 8> host_out{};
    ARGS(Buffer_ToHostBuffer, d2h);
    d2h.src = out_buf;
    d2h.dst = host_out.data();
    d2h.dst_size = host_out.size() * sizeof(float);
    check(g_api->PJRT_Buffer_ToHostBuffer(&d2h), "Buffer_ToHostBuffer");
    wait_event(d2h.event);

    for (size_t i = 0; i < host_in.size(); ++i) {
        require(host_out[i] == host_in[i] + 1.0f, "B1 output parity failure");
    }

    ARGS(Buffer_Destroy, d_in);
    d_in.buffer = h2d.buffer;
    (void)g_api->PJRT_Buffer_Destroy(&d_in);
    ARGS(Buffer_Destroy, d_out);
    d_out.buffer = out_buf;
    (void)g_api->PJRT_Buffer_Destroy(&d_out);
    if (g_api->PJRT_LoadedExecutable_Destroy) {
        ARGS(LoadedExecutable_Destroy, d_exec);
        d_exec.executable = loaded;
        (void)g_api->PJRT_LoadedExecutable_Destroy(&d_exec);
    }

    const auto load_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    const auto exec_us =
        std::chrono::duration_cast<std::chrono::microseconds>(t3 - t2).count();
    require(compile_calls == 0, "unexpected compile in run mode");
    std::cout << "B1_RUN_PASS compile_calls=" << compile_calls << " load_ms=" << load_ms
              << " first_exec_us=" << exec_us << " max_error=0\n";
}

}  // namespace

int main(int argc, char** argv) try {
    require(argc >= 5,
            "usage:\n"
            "  b1_aot_probe compile /abs/plugin.so <target> <out.bin> [module.mlir options.pb]\n"
            "  b1_aot_probe run     /abs/plugin.so <target> <in.bin>");
    const std::string mode = argv[1];
    Plugin plugin;
    plugin.open(argv[2], argv[3]);
    if (mode == "compile") {
        require(argc == 5 || argc == 7, "invalid arguments for compile mode");
        const std::string module = argc == 7 ? read_file(argv[5]) : built_in_module();
        const std::string options = argc == 7 ? read_file(argv[6]) : std::string();
        mode_compile(plugin, argv[4], module, options);
    } else if (mode == "run") {
        require(argc == 5, "invalid arguments for run mode");
        mode_run(plugin, argv[4]);
    } else {
        throw std::runtime_error("unknown mode (expected compile or run)");
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "B1_FAIL " << error.what() << "\n";
    return 1;
}
