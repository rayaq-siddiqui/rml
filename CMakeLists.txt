cmake_minimum_required(VERSION 3.24)
project(rml VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(RML_BUILD_TESTS "Build unit tests" ON)
option(RML_BUILD_BENCH "Build benchmarks" OFF)
option(RML_BUILD_EXAMPLES "Build examples" ON)
option(RML_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(RML_WERROR "Treat warnings as errors" ON)

include(cmake/Warnings.cmake)

add_subdirectory(src)

if(RML_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
