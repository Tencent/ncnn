set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR mips32el)

if(DEFINED ENV{MIPS_ROOT_PATH})
    file(TO_CMAKE_PATH $ENV{MIPS_ROOT_PATH} MIPS_ROOT_PATH)
else()
    message(FATAL_ERROR "MIPS_ROOT_PATH env must be defined")
endif()

set(MIPS_ROOT_PATH ${MIPS_ROOT_PATH} CACHE STRING "root path to mips toolchain")

set(CMAKE_C_COMPILER "${MIPS_ROOT_PATH}/bin/mips-linux-gnu-gcc")
set(CMAKE_CXX_COMPILER "${MIPS_ROOT_PATH}/bin/mips-linux-gnu-g++")

set(CMAKE_FIND_ROOT_PATH "${MIPS_ROOT_PATH}/mips-linux-gnu")

if(NOT CMAKE_FIND_ROOT_PATH_MODE_PROGRAM)
    set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
endif()
if(NOT CMAKE_FIND_ROOT_PATH_MODE_LIBRARY)
    set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
endif()
if(NOT CMAKE_FIND_ROOT_PATH_MODE_INCLUDE)
    set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
endif()
if(NOT CMAKE_FIND_ROOT_PATH_MODE_PACKAGE)
    set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
endif()

set(CMAKE_C_FLAGS_INIT "-march=xburst -mtune=xburst -mfp32 -mnan=legacy")
set(CMAKE_CXX_FLAGS_INIT "-march=xburst -mtune=xburst -mfp32 -mnan=legacy")

# FindThreads in the bundled cmake 3.8 runs CheckForPthreads.c
set(THREADS_PTHREAD_ARG 2 CACHE STRING "exit code of CheckForPthreads.c")

set(NCNN_MSA OFF CACHE BOOL "optimize mips platform with msa extension")
set(NCNN_MXU2 ON CACHE BOOL "optimize mips platform with mxu2 extension")

# export MIPS_ROOT_PATH=/path/to/mips-gcc520-glibc222-64bit-r3.2.1
# cmake -DCMAKE_TOOLCHAIN_FILE=../toolchains/ingenic-mxu2.toolchain.cmake ..
