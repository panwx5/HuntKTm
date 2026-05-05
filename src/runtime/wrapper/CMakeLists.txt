add_library(Wrapper SHARED
    wrapper.cpp
    runtime_interface.cpp
)
target_compile_features(Wrapper PRIVATE cxx_range_for cxx_auto_type)
find_library(
    CUDART_LIBRARY
    NAMES hcruntime htc-runtime64 cudart
    HINTS
        ${HPCC_PATH}/lib64
        ${HPCC_PATH}/lib
        ${CU_BRIDGE_PATH}/lib64
        ${CU_BRIDGE_PATH}/lib
)
target_link_libraries(Wrapper PRIVATE ${CUDART_LIBRARY})
set(CMAKE_CXX_FLAGS "-g -O3")

# if(WRAPPER_DEBUG)
#     add_definitions(-DWRAPPER_DEBUG -DRUNTIME_DEBUG)
# endif()
