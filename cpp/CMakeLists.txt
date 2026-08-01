cmake_minimum_required(VERSION 3.16)
project(inlight VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Warnings are on, including conversion warnings, and they are errors.
#
# Two accidental float64 promotions in the Python version are part of what this port
# exists to eliminate. -Wconversion and -Wdouble-promotion are what stop the same class
# of bug reappearing here: a float that quietly widens to a double, or a size_t that
# quietly narrows to an int, becomes a build failure rather than a silent slowdown or a
# wrong pixel.
add_library(inlight_warnings INTERFACE)
if(MSVC)
  target_compile_options(inlight_warnings INTERFACE /W4 /WX)
else()
  target_compile_options(inlight_warnings INTERFACE
    -Wall -Wextra -Wpedantic -Werror
    -Wconversion -Wsign-conversion -Wdouble-promotion
    -Wshadow -Wold-style-cast -Wcast-qual -Wnon-virtual-dtor -Wnull-dereference
  )
endif()

# The core. No dependencies: no OpenCV, no BLAS, no FFT, no linear algebra library.
# Image decode and encode stay outside it and never appear in this target.
add_library(inlight STATIC
  src/inlight.cpp
  src/pipeline.cpp
  src/resize.cpp
  src/solver.cpp
)
target_include_directories(inlight
  PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(inlight PRIVATE inlight_warnings)
set_target_properties(inlight PROPERTIES POSITION_INDEPENDENT_CODE ON)

# A shared library too, since that is what a JNI or Swift consumer will load. Same
# sources, same C ABI.
add_library(inlight_shared SHARED
  src/inlight.cpp
  src/pipeline.cpp
  src/resize.cpp
  src/solver.cpp
)
target_include_directories(inlight_shared
  PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(inlight_shared PRIVATE inlight_warnings)
set_target_properties(inlight_shared PROPERTIES OUTPUT_NAME inlight)

# Test harness driver. PPM is the only format it knows, and that knowledge lives here
# rather than in the library on purpose.
add_executable(inlight_cli tools/inlight_cli.cpp)
target_link_libraries(inlight_cli PRIVATE inlight inlight_warnings)
target_include_directories(inlight_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# Exposes the ported resize kernel on its own, so harness/verify_resize.py can check it
# against the real Pillow rather than against a frozen fixture.
add_executable(resize_probe tools/resize_probe.cpp src/resize.cpp)
target_link_libraries(resize_probe PRIVATE inlight_warnings)
target_include_directories(resize_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

enable_testing()

add_executable(inlight_tests
  tests/test_main.cpp
  tests/test_resize.cpp
  tests/test_solver.cpp
  tests/test_numeric.cpp
  tests/test_api.cpp
)
target_link_libraries(inlight_tests PRIVATE inlight inlight_warnings)
target_include_directories(inlight_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
add_test(NAME inlight_tests COMMAND inlight_tests)
