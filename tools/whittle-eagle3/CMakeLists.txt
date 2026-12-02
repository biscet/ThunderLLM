add_executable(llama-whittle-eagle3-capture capture.cpp)
target_link_libraries(llama-whittle-eagle3-capture PRIVATE llama-common llama ggml)
target_include_directories(llama-whittle-eagle3-capture PRIVATE ../../src)
target_compile_features(llama-whittle-eagle3-capture PRIVATE cxx_std_17)
