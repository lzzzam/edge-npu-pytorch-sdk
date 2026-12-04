# Third-party dependencies. Prefer an installed package (e.g. pybind11 from the
# scikit-build-core build environment), fall back to FetchContent.
include_guard(GLOBAL)
include(FetchContent)

macro(edge_accel_fetch_pybind11)
  if(NOT TARGET pybind11::module)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
      FetchContent_Declare(
        pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG v2.13.6
        GIT_SHALLOW TRUE)
      FetchContent_MakeAvailable(pybind11)
    endif()
  endif()
endmacro()

macro(edge_accel_fetch_catch2)
  if(NOT TARGET Catch2::Catch2WithMain)
    find_package(Catch2 3 CONFIG QUIET)
    if(NOT Catch2_FOUND)
      FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.7.1
        GIT_SHALLOW TRUE)
      FetchContent_MakeAvailable(Catch2)
      list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")
    endif()
  endif()
endmacro()
