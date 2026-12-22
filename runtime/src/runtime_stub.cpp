#include "gmx_nnpot_aot.h"

#include <string>

namespace {

thread_local std::string g_last_error;

gmx_nnpot_aot_status_t set_error(gmx_nnpot_aot_status_t code, const char* msg) {
    g_last_error = msg ? msg : "";
    return code;
}

}  // namespace

extern "C" {

gmx_nnpot_aot_status_t gmx_nnpot_aot_load(const gmx_nnpot_aot_load_args_t* args) {
    if (!args || args->struct_size < sizeof(gmx_nnpot_aot_load_args_t) || !args->out_handle) {
        return set_error(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,
                         "invalid gmx_nnpot_aot_load_args_t");
    }
    if (args->abi_major != GMX_NNPOT_AOT_ABI_MAJOR) {
        return set_error(GMX_NNPOT_AOT_ERR_ABI_MISMATCH,
                         "ABI major version mismatch");
    }
    *args->out_handle = nullptr;
    return set_error(GMX_NNPOT_AOT_ERR_NOT_IMPLEMENTED,
                     "built without PJRT headers");
}

gmx_nnpot_aot_status_t gmx_nnpot_aot_bind(const gmx_nnpot_aot_bind_args_t* args) {
    if (!args || args->struct_size < sizeof(gmx_nnpot_aot_bind_args_t) || !args->out_binding) {
        return set_error(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,
                         "invalid gmx_nnpot_aot_bind_args_t");
    }
    *args->out_binding = nullptr;
    return set_error(GMX_NNPOT_AOT_ERR_NOT_IMPLEMENTED,
                     "built without PJRT headers");
}

gmx_nnpot_aot_status_t gmx_nnpot_aot_enqueue(const gmx_nnpot_aot_enqueue_args_t* args) {
    if (!args || args->struct_size < sizeof(gmx_nnpot_aot_enqueue_args_t)) {
        return set_error(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,
                         "invalid gmx_nnpot_aot_enqueue_args_t");
    }
    return set_error(GMX_NNPOT_AOT_ERR_NOT_IMPLEMENTED,
                     "built without PJRT headers");
}

gmx_nnpot_aot_status_t gmx_nnpot_aot_package_info(const void*, size_t, gmx_nnpot_aot_package_info_t*) {
    return set_error(GMX_NNPOT_AOT_ERR_NOT_IMPLEMENTED, "built without PJRT headers");
}

gmx_nnpot_aot_status_t gmx_nnpot_aot_set_graph(gmx_nnpot_aot_binding_t*, const gmx_nnpot_aot_graph_t*) {
    return set_error(GMX_NNPOT_AOT_ERR_NOT_IMPLEMENTED, "built without PJRT headers");
}

gmx_nnpot_aot_status_t gmx_nnpot_aot_launch(gmx_nnpot_aot_binding_t*, const gmx_nnpot_aot_step_t*) {
    return set_error(GMX_NNPOT_AOT_ERR_NOT_IMPLEMENTED, "built without PJRT headers");
}

void gmx_nnpot_aot_release_binding(gmx_nnpot_aot_binding_t*) {}

void gmx_nnpot_aot_release(gmx_nnpot_aot_handle_t*) {}

const char* gmx_nnpot_aot_last_error(void) {
    return g_last_error.c_str();
}

}  // extern "C"
