add_executable(RuntimeScheduler
    scheduler.cpp
)
target_compile_features(RuntimeScheduler PRIVATE cxx_range_for cxx_auto_type)
target_compile_definitions(RuntimeScheduler PRIVATE HUNTKTM_LIBSTATUS_BACKEND_METAX_STUB)

include_directories(${CMAKE_SOURCE_DIR})

# link C++ runtime and CUDA runtime
message("libstatus directory: ${CMAKE_SOURCE_DIR}/libstatus")
message("CUDA include directory: ${CUDA_INCLUDE_DIRS}")
find_library(
    CUDART_LIBRARY
    NAMES hcruntime htc-runtime64
    HINTS
        ${HPCC_PATH}/lib64
        ${HPCC_PATH}/lib
        ${CU_BRIDGE_PATH}/lib64
        ${CU_BRIDGE_PATH}/lib
)
find_library(LIBSTATUS status HINTS ${CMAKE_SOURCE_DIR}/libstatus)

target_link_directories(RuntimeScheduler PRIVATE ${CMAKE_SOURCE_DIR}/libstatus)
target_link_libraries(RuntimeScheduler PRIVATE rt ${CUDART_LIBRARY} pthread ${LIBSTATUS})
set(CMAKE_CXX_FLAGS "-g -O3")

# if(RUNTIME_SHCEDULER_DEBUG)
#     add_definitions(-DRUNTIME_SHCEDULER_DEBUG)
# endif()
