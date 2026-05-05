cmake_minimum_required(VERSION 3.21)

project(MultiGPU-Scheduler VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(HPCC_PATH "/opt/hpcc" CACHE PATH "Metax HPCC installation root")
set(CU_BRIDGE_PATH "/opt/hpcc-3.3.0/tools/cu-bridge" CACHE PATH "Metax cu-bridge compatibility toolkit root")
set(CUDA_INCLUDE_DIRS "${CU_BRIDGE_PATH}/include" CACHE PATH "CUDA compatibility include directory")
set(HUNTKTM_LLVM_ROOT "$ENV{HOME}/.local/llvm12" CACHE PATH "Preferred LLVM installation root for building HuntKTm passes")
set(HUNTKTM_LLVM19_ROOT "/opt/hpcc-3.3.0/htgpu_llvm" CACHE PATH "LLVM19 toolchain root for host-only IR pass execution")

option(HUNTKTM_DISABLE_ASYNC_MEMPOOL "Disable async allocation and mempool paths for Metax bring-up" ON)
option(HUNTKTM_BUILD_PASSES "Build LLVM-based HuntKTm passes when LLVM development files are available" ON)
option(HUNTKTM_BUILD_PASSES_LLVM19 "Build an LLVM19-compatible copy of HuntKTm passes for htcc host-only IR" OFF)

if(EXISTS "${HUNTKTM_LLVM_ROOT}/lib/cmake/llvm/LLVMConfig.cmake")
    list(PREPEND CMAKE_PREFIX_PATH "${HUNTKTM_LLVM_ROOT}")
    set(LLVM_DIR "${HUNTKTM_LLVM_ROOT}/lib/cmake/llvm" CACHE PATH "LLVM CMake package directory" FORCE)
endif()

find_package(LLVM CONFIG QUIET)
if(LLVM_FOUND)
    message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION}")
    message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")
    if(NOT HUNTKTM_BUILD_PASSES)
        set(HUNTKTM_BUILD_PASSES ON CACHE BOOL "Build LLVM-based HuntKTm passes when LLVM development files are available" FORCE)
    endif()
    include_directories(${LLVM_INCLUDE_DIRS})
    link_directories(${LLVM_LIBRARY_DIRS})
    separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
    add_definitions(${LLVM_DEFINITIONS_LIST})
else()
    message(WARNING "LLVM development package not found; LLVM passes will be skipped in this build.")
    set(HUNTKTM_BUILD_PASSES OFF CACHE BOOL "Build LLVM-based HuntKTm passes when LLVM development files are available" FORCE)
endif()



message(STATUS "Found CUDA include dirs ${CUDA_INCLUDE_DIRS}")
include_directories(${CUDA_INCLUDE_DIRS})
include_directories(${CU_BRIDGE_PATH}/include)
include_directories(${HPCC_PATH}/include)

if(HUNTKTM_DISABLE_ASYNC_MEMPOOL)
    add_compile_definitions(HUNTKTM_DISABLE_ASYNC_MEMPOOL=1)
endif()

message(STATUS "C compiler: ${CMAKE_C_COMPILER}")
message(STATUS "C++ compiler: ${CMAKE_CXX_COMPILER}")

add_subdirectory(src)
