cmake_minimum_required(VERSION 3.16)
project(tiny_gpu_driver CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(TGD_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(TGD_TSAN "Build with ThreadSanitizer" OFF)

find_package(Threads REQUIRED)

add_library(tgd
  src/common/packets.cpp
  src/common/image.cpp
  src/kmd/memory.cpp
  src/kmd/kmd.cpp
  src/gpu/gpu.cpp
  src/umd/umd.cpp)
target_include_directories(tgd PUBLIC src)
target_link_libraries(tgd PUBLIC Threads::Threads)

if(MSVC)
  target_compile_options(tgd PUBLIC /W4)
else()
  target_compile_options(tgd PUBLIC -Wall -Wextra -Wpedantic -Wshadow)
endif()
if(TGD_SANITIZE)
  target_compile_options(tgd PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(tgd PUBLIC -fsanitize=address,undefined)
endif()
if(TGD_TSAN)
  target_compile_options(tgd PUBLIC -fsanitize=thread)
  target_link_options(tgd PUBLIC -fsanitize=thread)
endif()

add_executable(tgd_demo demo/main.cpp)
target_link_libraries(tgd_demo tgd)

add_executable(tgd_cmddump tools/cmddump.cpp)
target_link_libraries(tgd_cmddump tgd)

enable_testing()
add_executable(tgd_tests tests/tests.cpp)
target_link_libraries(tgd_tests tgd)
add_test(NAME tgd_tests COMMAND tgd_tests)
