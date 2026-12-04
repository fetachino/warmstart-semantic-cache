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

set(WARMSTART_SOURCES
  src/types.cpp
  src/sha256.cpp
  src/cache_key.cpp
  src/policy.cpp
  src/metrics.cpp
  src/cache_engine.cpp
  src/embedding/hashed_ngram.cpp
  src/embedding/openai_compat.cpp
  src/storage/memory_store.cpp
  src/storage/file_store.cpp
  src/adapters/inference_provider.cpp
  src/adapters/openai_chat.cpp
  src/adapters/cached_completer.cpp
  src/json_util.cpp
  src/config.cpp
  src/engine_factory.cpp
)

add_library(warmstart_core STATIC ${WARMSTART_SOURCES})
target_include_directories(warmstart_core PUBLIC include PRIVATE third_party src)
target_link_libraries(warmstart_core PUBLIC Threads::Threads CURL::libcurl)

if(WARMSTART_SANITIZE)
  target_compile_options(warmstart_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -g)
  target_link_options(warmstart_core PUBLIC -fsanitize=address,undefined)
elseif(WARMSTART_TSAN)
  target_compile_options(warmstart_core PUBLIC -fsanitize=thread -fno-omit-frame-pointer -g)
  target_link_options(warmstart_core PUBLIC -fsanitize=thread)
endif()

add_executable(warmstart app/warmstart_cli.cpp app/demo_cmd.cpp)
target_include_directories(warmstart PRIVATE src)
target_link_libraries(warmstart PRIVATE warmstart_core)

add_executable(warmstart-bench benchmarks/bench_main.cpp)
target_include_directories(warmstart-bench PRIVATE third_party)
target_link_libraries(warmstart-bench PRIVATE warmstart_core)

if(WARMSTART_BUILD_SERVER)
  target_sources(warmstart_core PRIVATE
    src/net/http_server.cpp
    src/server/routes.cpp
  )
  target_sources(warmstart PRIVATE app/server_cmd.cpp)
  target_compile_definitions(warmstart PRIVATE WARMSTART_WITH_SERVER=1)
endif()

if(WARMSTART_BUILD_TESTS)
  add_executable(warmstart-tests
    tests/test_main.cpp
    tests/test_cache_key.cpp
    tests/test_hashed_ngram.cpp
    tests/test_memory_store.cpp
    tests/test_file_store.cpp
    tests/test_policy.cpp
    tests/test_cache_engine.cpp
    tests/test_concurrency.cpp
    tests/test_cached_completer.cpp
  )
  target_include_directories(warmstart-tests PRIVATE third_party)
  target_link_libraries(warmstart-tests PRIVATE warmstart_core)
endif()

install(TARGETS warmstart warmstart-bench RUNTIME DESTINATION bin)
