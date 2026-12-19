add_library(gmx_nnpot_aot_runtime STATIC
    src/runtime_stub.cpp
)

target_include_directories(gmx_nnpot_aot_runtime
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
