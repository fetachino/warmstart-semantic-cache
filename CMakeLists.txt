cmake_minimum_required(VERSION 3.16)
project(warmstart VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

option(WARMSTART_BUILD_TESTS "Build test suite" ON)
option(WARMSTART_BUILD_SERVER "Build HTTP server and demo stack" ON)
option(WARMSTART_SANITIZE "Enable ASan/UBSan on supported compilers" OFF)
option(WARMSTART_TSAN "Enable ThreadSanitizer instead of ASan/UBSan" OFF)

find_package(Threads REQUIRED)
find_package(CURL REQUIRED)

# Targets are introduced by the subsystem commits that add their sources.
