# SPDX-License-Identifier: BSD-3-Clause

foreach(threads -1 0 invalid)
    execute_process(COMMAND $ENV{TESTS_EXECUTABLE_LOADER} $ENV{TESTS_EXECUTABLE_LOADER_ARGUMENTS} "${TEST_EXECUTABLE}" 1 ${threads} 0 -1 0
        RESULT_VARIABLE result ERROR_VARIABLE error TIMEOUT 20)
    if(result STREQUAL "0" OR NOT error MATCHES "num threads must be positive")
        message(FATAL_ERROR "threads=${threads}: expected an error, got ${result}: ${error}")
    endif()
endforeach()

# A small real network verifies that a positive thread count still runs inference.
set(model "${TEST_DIR}/benchncnn_threads.param")
file(WRITE "${model}" "7767517\n2 2\nInput input 0 1 in0\nReLU relu 1 1 in0 out0\n")
execute_process(COMMAND $ENV{TESTS_EXECUTABLE_LOADER} $ENV{TESTS_EXECUTABLE_LOADER_ARGUMENTS} "${TEST_EXECUTABLE}" 1 1 0 -1 0 "param=${model}" "shape=[4,4,1]"
    RESULT_VARIABLE result ERROR_VARIABLE error TIMEOUT 30)
if(NOT result STREQUAL "0" OR NOT error MATCHES "num_threads = 1" OR NOT error MATCHES "avg =")
    message(FATAL_ERROR "valid thread count failed: ${result}: ${error}")
endif()
