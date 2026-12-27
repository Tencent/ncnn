#!/bin/bash
set -e

export TESTS_EXECUTABLE_LOADER=qemu-x86_64
export TESTS_EXECUTABLE_LOADER_ARGUMENTS="-cpu;Nehalem"

tests=(test_pooling test_convolution test_convolutiondepthwise test_convolutiondepthwise_1 test_convolutiondepthwise_oom
       test_roialign test_lrn test_binaryop test_unaryop test_reduction test_gemm test_sdpa test_sdpa_oom test_multiheadattention test_net)
pattern=$(IFS='|'; echo "^(${tests[*]})$")
cmake --build . -j "$(nproc)" --target "${tests[@]}"
ctest --output-on-failure -j "$(nproc)" -R "$pattern"

# link optimized objects first so their weak definitions take precedence
objects=("$PWD"/src/CMakeFiles/ncnn.dir/layer/x86/*_x86_"$1".cpp.o)
cmake -DCMAKE_EXE_LINKER_FLAGS="${objects[*]}" .
cmake --build . -j "$(nproc)" --target "${tests[@]}"
ctest --output-on-failure -j "$(nproc)" -R "$pattern"
