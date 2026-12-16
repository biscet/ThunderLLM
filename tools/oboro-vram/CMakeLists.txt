cmake_minimum_required(VERSION 3.22)
project(OboroVRAM LANGUAGES CXX CUDA)

find_package(CUDAToolkit 12 REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

set(OVR_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/src/ggml-cuda/oboro")
add_library(oboro_vram SHARED "${OVR_SOURCE_DIR}/ovr.cpp" "${OVR_SOURCE_DIR}/ovr.h")
target_include_directories(oboro_vram PUBLIC "${OVR_SOURCE_DIR}")
target_link_libraries(oboro_vram PRIVATE CUDA::cudart CUDA::cuda_driver)

add_executable(ovr-bench tools/bench.cpp)
target_link_libraries(ovr-bench PRIVATE oboro_vram CUDA::cudart)
add_executable(sharded examples/sharded.cu)
target_link_libraries(sharded PRIVATE oboro_vram CUDA::cudart)

include(CTest)
if (BUILD_TESTING)
    find_package(Threads REQUIRED)
    add_executable(transport tests/transport.cpp)
    target_link_libraries(transport PRIVATE oboro_vram CUDA::cudart Threads::Threads)

    add_test(NAME transport COMMAND transport 0 1)
    add_test(NAME shards COMMAND sharded 0 1)
    set_tests_properties(transport shards PROPERTIES RUN_SERIAL TRUE)

    find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
    if (Python3_Interpreter_FOUND)
        add_test(NAME python-api COMMAND "${Python3_EXECUTABLE}"
                 -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/python_api.py" 0 1)
        set_tests_properties(python-api PROPERTIES RUN_SERIAL TRUE
                            ENVIRONMENT "OVR_LIBRARY=$<TARGET_FILE:oboro_vram>")
    endif()
endif()
