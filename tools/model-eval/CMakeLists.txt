add_executable(thunder-quantize-copy quantize-copy.cpp)
target_link_libraries(thunder-quantize-copy PRIVATE ggml)
target_compile_features(thunder-quantize-copy PRIVATE cxx_std_17)

add_executable(thunder-score-gold score-gold.cpp)
target_link_libraries(thunder-score-gold PRIVATE llama-common llama ggml)
target_compile_features(thunder-score-gold PRIVATE cxx_std_17)

add_executable(thunder-trace-weights trace-weights.cpp)
target_link_libraries(thunder-trace-weights PRIVATE llama-common llama ggml)
target_compile_features(thunder-trace-weights PRIVATE cxx_std_17)
