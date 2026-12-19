cmake_minimum_required(VERSION 3.20)
project(gmx_nnpot_aot VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(GMX_NNPOT_AOT_BUILD_RUNTIME "Build native PJRT runtime library" ON)
option(GMX_NNPOT_AOT_BUILD_INTEROP "Build P0 B1/B2 interop probes (Linux/POSIX)" ON)
set(PJRT_INCLUDE_DIR "" CACHE PATH "Directory containing pjrt_c_api.h from OpenXLA")

if(GMX_NNPOT_AOT_BUILD_RUNTIME)
    add_subdirectory(runtime)
endif()

if(GMX_NNPOT_AOT_BUILD_INTEROP)
    if(UNIX AND NOT APPLE)
        add_subdirectory(interop)
    else()
        message(STATUS "Skipping interop probes: target platform is Linux/CUDA (current: ${CMAKE_SYSTEM_NAME})")
    endif()
endif()
