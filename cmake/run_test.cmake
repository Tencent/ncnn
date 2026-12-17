
set(workdir "${CMAKE_CURRENT_BINARY_DIR}")
if(TEST_GCOV)
    # keep each coverage stream separate and preserve relative paths to examples
    string(RANDOM LENGTH 12 suffix)
    set(workdir "${CMAKE_CURRENT_BINARY_DIR}/../gcov.${suffix}")
    file(MAKE_DIRECTORY "${workdir}")
endif()

execute_process(COMMAND $ENV{TESTS_EXECUTABLE_LOADER} $ENV{TESTS_EXECUTABLE_LOADER_ARGUMENTS} ${TEST_EXECUTABLE} $ENV{TESTS_ARGUMENTS} WORKING_DIRECTORY "${workdir}" RESULT_VARIABLE result)
if(NOT "${result}" STREQUAL "0")
    message(FATAL_ERROR "Test failed with return value '${result}'")
endif()

if(TEST_GCOV)
    file(SIZE "${workdir}/coverage.gcfn" size)
    if(NOT size)
        message(FATAL_ERROR "Empty coverage stream")
    endif()
endif()
