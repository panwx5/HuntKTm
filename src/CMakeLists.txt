include_directories(${CMAKE_SOURCE_DIR}/include)

if(HUNTKTM_BUILD_PASSES)
    add_subdirectory(passes)
endif()
add_subdirectory(runtime)
