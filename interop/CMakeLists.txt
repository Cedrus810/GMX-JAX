if(NOT PJRT_INCLUDE_DIR OR NOT EXISTS "${PJRT_INCLUDE_DIR}/pjrt_c_api.h")
    message(STATUS "Skipping interop probes: set -DPJRT_INCLUDE_DIR=/path/to/xla/xla/pjrt/c containing pjrt_c_api.h")
    return()
endif()

add_executable(b1_aot_probe b1_aot_probe.cpp)
target_include_directories(b1_aot_probe PRIVATE "${PJRT_INCLUDE_DIR}")
target_link_libraries(b1_aot_probe PRIVATE ${CMAKE_DL_LIBS})

add_executable(b2_cuda_probe b2_cuda_probe.cpp)
target_include_directories(b2_cuda_probe PRIVATE "${PJRT_INCLUDE_DIR}")
target_link_libraries(b2_cuda_probe PRIVATE ${CMAKE_DL_LIBS})
