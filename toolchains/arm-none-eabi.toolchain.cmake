set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR arm)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

set(CMAKE_C_COMPILER arm-none-eabi-gcc)
set(CMAKE_CXX_COMPILER arm-none-eabi-g++)

set(ARM_CPU cortex-m55 CACHE STRING "Arm Cortex-M processor")
set(ARM_FLOAT_ABI hard CACHE STRING "Arm floating-point ABI")

option(NCNN_OPENMP "openmp support" OFF)
option(NCNN_THREADS "build with threads" OFF)
option(NCNN_RUNTIME_CPU "runtime dispatch cpu routines" OFF)
option(NCNN_SIMPLESTL "minimal cpp stl structure emulation" ON)
option(NCNN_DISABLE_PIC "disable position-independent code" ON)
option(NCNN_BUILD_BENCHMARK "build benchmark" OFF)

set(CMAKE_C_FLAGS_INIT "-mcpu=${ARM_CPU} -mthumb -mfloat-abi=${ARM_FLOAT_ABI}")
set(CMAKE_CXX_FLAGS_INIT "${CMAKE_C_FLAGS_INIT}")
if(NCNN_SIMPLESTL)
    set(CMAKE_CXX_FLAGS_INIT "${CMAKE_CXX_FLAGS_INIT} -nostdinc++")
endif()

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
