cmake_minimum_required(VERSION 3.20)
project(edge_accel_sdk VERSION 0.1.0 LANGUAGES C CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

if(SKBUILD)
  set(_edge_accel_in_wheel ON)
  set(_edge_accel_standalone OFF)
else()
  set(_edge_accel_in_wheel OFF)
  set(_edge_accel_standalone ON)
endif()

option(EDGE_ACCEL_BUILD_PYTHON "Build the pybind11 extension module" ${_edge_accel_in_wheel})
option(EDGE_ACCEL_BUILD_TESTS "Build the Catch2 C++ unit tests" ${_edge_accel_standalone})
option(EDGE_ACCEL_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

# Swapping the math is a one-line change: point this at another kernel_ops.h implementation.
set(EDGE_ACCEL_KERNEL_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/lif_snn_kernel.c"
    CACHE FILEPATH "C source file implementing kernel_default_ops()")

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(edge_accel_warnings INTERFACE)
if(MSVC)
  target_compile_options(edge_accel_warnings INTERFACE /W4 /permissive-
                         $<$<BOOL:${EDGE_ACCEL_WARNINGS_AS_ERRORS}>:/WX>)
else()
  target_compile_options(edge_accel_warnings INTERFACE -Wall -Wextra -Wpedantic -Wconversion
                         $<$<BOOL:${EDGE_ACCEL_WARNINGS_AS_ERRORS}>:-Werror>)
endif()

# [MATH MODULE] Bare-metal style C11 kernel.
add_library(edge_accel_kernel STATIC ${EDGE_ACCEL_KERNEL_SOURCE})
target_include_directories(edge_accel_kernel PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_link_libraries(edge_accel_kernel PRIVATE edge_accel_warnings)

# [PLUMBING] C++ runtime: register file, DMA checks, kernel dispatch.
add_library(edge_accel_runtime STATIC cpp/src/device_driver.cpp)
target_link_libraries(edge_accel_runtime PUBLIC edge_accel_kernel PRIVATE edge_accel_warnings)

if(EDGE_ACCEL_BUILD_PYTHON)
  include(Dependencies)
  edge_accel_fetch_pybind11()
  pybind11_add_module(_core MODULE cpp/src/bindings.cpp)
  target_link_libraries(_core PRIVATE edge_accel_runtime edge_accel_warnings)
  target_compile_definitions(_core PRIVATE EDGE_ACCEL_VERSION="${PROJECT_VERSION}")
  install(TARGETS _core LIBRARY DESTINATION edge_accel_sdk)
endif()

if(EDGE_ACCEL_BUILD_TESTS)
  include(Dependencies)
  edge_accel_fetch_catch2()
  enable_testing()
  add_executable(test_cpp_runtime cpp/tests/test_cpp_runtime.cpp)
  target_link_libraries(test_cpp_runtime PRIVATE edge_accel_runtime Catch2::Catch2WithMain
                        edge_accel_warnings)
  include(Catch)
  catch_discover_tests(test_cpp_runtime)
endif()
