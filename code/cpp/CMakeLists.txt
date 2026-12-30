# CMakeLists.txt

cmake_minimum_required(VERSION 3.5)
project(bindings)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Preserve the original single-config default but respect explicit build types.
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()
add_compile_options($<$<CONFIG:Debug>:-O2>)

find_package(pybind11 REQUIRED)
find_package(Eigen3 REQUIRED)

include_directories( ${EIGEN3_INCLUDE_DIRS} )

pybind11_add_module(bindings bindings.cpp)
